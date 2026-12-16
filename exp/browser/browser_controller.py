"""Reusable asynchronous Playwright Chromium controller.

Provides controlled browser lifecycle, navigation security enforcement,
dynamic semantic/DOM element resolution with strict ambiguity detection,
dialog/popup/crash handling, and secret-safe state reporting.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, Union

from playwright.async_api import (
    Browser,
    BrowserContext,
    Dialog,
    Frame,
    Locator,
    Page,
    Playwright,
    Route,
    TimeoutError as PlaywrightTimeoutError,
    async_playwright,
)
from pydantic import SecretStr

from browser.browser_actions import (
    BrowserAction,
    BrowserActionType,
    ElementReference,
    ScrollDirection,
)
from browser.browser_state import (
    ActionExecutionResult,
    ActionValidationError,
    AmbiguousElementError,
    BrowserCrashError,
    BrowserError,
    BrowserLaunchError,
    BrowserState,
    BrowserTimeoutError,
    DetachedElementError,
    DialogRecord,
    DialogType,
    DOMElementSnapshot,
    ElementNotFoundError,
    NavigationPolicy,
    PageClosedError,
    TabInfo,
    UnauthorizedNavigationError,
)
from core.config import AppConfig, NavFormsConfig, configure_logging, redact_secrets

DialogConfirmationCallback = Callable[[DialogRecord], Union[bool, Awaitable[bool]]]

_DOM_INDEX_JS = r"""
() => {
  const selector = [
    'a[href]',
    'button',
    'input:not([type="hidden"])',
    'select',
    'textarea',
    '[role="button"]',
    '[role="link"]',
    '[role="textbox"]',
    '[role="searchbox"]',
    '[role="combobox"]',
    '[role="checkbox"]',
    '[role="radio"]',
    '[role="menuitem"]',
    '[role="tab"]',
    '[role="switch"]',
    '[role="option"]',
    '.ng-option',
    '.mat-option',
    '.dropdown-item',
    '[contenteditable="true"]',
    '[tabindex]:not([tabindex="-1"])',
    'i[title], i[aria-label], span[title], span[aria-label], svg[aria-label], [role="img"][aria-label]',
    'td a, td button, td i, td span, td svg, td img, td div'
  ].join(',');

  const implicitRole = (el) => {
    const explicit = el.getAttribute('role');
    if (explicit) return explicit.trim().toLowerCase();
    const tag = el.tagName.toLowerCase();
    if (tag === 'button') return 'button';
    if (tag === 'a' && el.hasAttribute('href')) return 'link';
    if (tag === 'select') return 'combobox';
    if (tag === 'textarea') return 'textbox';
    if (tag === 'input') {
      const t = (el.getAttribute('type') || 'text').toLowerCase();
      if (t === 'checkbox') return 'checkbox';
      if (t === 'radio') return 'radio';
      if (t === 'submit' || t === 'button' || t === 'reset') return 'button';
      if (t === 'search') return 'searchbox';
      return 'textbox';
    }
    return null;
  };

  const getLabelText = (el) => {
    const id = el.getAttribute('id');
    if (id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(id)}"]`);
      if (lbl) return lbl.innerText.trim();
    }
    const parentLabel = el.closest('label');
    if (parentLabel) {
      const clone = parentLabel.cloneNode(true);
      clone.querySelectorAll('input, select, textarea, button').forEach(n => n.remove());
      const txt = clone.innerText ? clone.innerText.trim() : clone.textContent.trim();
      if (txt) return txt;
    }
    // Generic single-field wrapper label lookup for Angular/React/Vue form controls only
    const tag = el.tagName.toLowerCase();
    const role = (el.getAttribute('role') || '').toLowerCase();
    const isFormControl = (
      tag === 'input' || tag === 'select' || tag === 'textarea'
      || role === 'combobox' || role === 'textbox' || role === 'searchbox'
    );
    if (!isFormControl) return null;

    const controlSel = 'input:not([type="hidden"]), select, textarea, [role="combobox"]';
    let cur = el.parentElement;
    for (let depth = 0; depth < 6 && cur && cur !== document.body && cur !== document.documentElement; depth++) {
      if (cur.tagName.toLowerCase() === 'form') break;
      const controlsInside = Array.from(cur.querySelectorAll(controlSel)).filter(
        c => !c.closest('.ng-input') || c === el || c.contains(el) || el.contains(c)
      );
      const uniqueGroups = new Set(controlsInside.map(c => c.closest('ng-select') || c));
      if (uniqueGroups.size > 1) break;

      for (const lblEl of cur.querySelectorAll('label, legend, [class*="label"]')) {
        if (lblEl.contains(el)) continue;
        const lblFor = lblEl.getAttribute('for');
        if (lblFor && lblFor !== el.getAttribute('id')) continue;
        const txt = (lblEl.innerText || lblEl.textContent || '').replace(/\s+/g, ' ').trim();
        if (txt && txt.length <= 60 && !/is required$/i.test(txt)) {
          return txt.replace(/\s*\*$/, '').trim();
        }
      }
      cur = cur.parentElement;
    }
    return null;
  };

  const getAriaLabelledBy = (el) => {
    const ids = el.getAttribute('aria-labelledby');
    if (!ids) return null;
    const parts = ids.split(/\s+/).map(id => document.getElementById(id)).filter(Boolean);
    const text = parts.map(p => (p.innerText || p.textContent || '').trim()).filter(Boolean).join(' ');
    return text || null;
  };

  const buildDomPath = (el) => {
    const segments = [];
    let cur = el;
    while (cur && cur.nodeType === Node.ELEMENT_NODE) {
      const tag = cur.tagName.toLowerCase();
      if (tag === 'html') {
        segments.unshift('html');
        break;
      }
      if (tag === 'body') {
        segments.unshift('body');
        break;
      }
      let index = 1;
      let sib = cur.previousElementSibling;
      while (sib) {
        if (sib.tagName === cur.tagName) index++;
        sib = sib.previousElementSibling;
      }
      segments.unshift(`${tag}:nth-of-type(${index})`);
      cur = cur.parentElement;
    }
    return segments.join(' > ');
  };

  const isVisible = (el) => {
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) === 0) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };

  const seen = new Set();
  const results = [];
  let counter = 0;

  const getTableColumnHeader = (el) => {
    const td = el.closest('td');
    if (!td) return null;
    const table = td.closest('table');
    if (!table) return null;
    const headers = table.querySelectorAll('thead th');
    const th = headers[td.cellIndex];
    if (!th) return null;
    const txt = (th.innerText || th.textContent || '').replace(/\s+/g, ' ').trim();
    return txt ? txt.slice(0, 60) : null;
  };

  for (const el of document.querySelectorAll(selector)) {
    if (seen.has(el) || !isVisible(el)) continue;
    const tag = el.tagName.toLowerCase();
    const isExplicitInteractive = (
      (tag === 'a' && el.hasAttribute('href'))
      || tag === 'button'
      || tag === 'input'
      || tag === 'select'
      || tag === 'textarea'
      || ['button', 'link', 'textbox', 'searchbox', 'combobox', 'checkbox', 'radio', 'menuitem', 'tab', 'switch', 'option'].includes((el.getAttribute('role') || '').toLowerCase())
      || el.classList.contains('ng-option')
      || el.classList.contains('mat-option')
      || el.classList.contains('dropdown-item')
      || el.isContentEditable
      || (el.hasAttribute('tabindex') && el.getAttribute('tabindex') !== '-1')
    );
    if (!isExplicitInteractive) {
      if (el.closest('a[href], button, [role="button"], [role="link"]')) continue;
      // Avoid indexing both an outer clickable wrapper and its inner svg/i/span in a table cell
      let parentSeenPointer = false;
      let p = el.parentElement;
      while (p && p.tagName.toLowerCase() !== 'td' && p !== document.body) {
        if (seen.has(p)) {
          parentSeenPointer = true;
          break;
        }
        p = p.parentElement;
      }
      if (parentSeenPointer) continue;

      const hasTip = Boolean(
        el.getAttribute('title') || el.getAttribute('aria-label') || el.getAttribute('mattooltip') || el.getAttribute('data-tooltip')
      );
      if (window.getComputedStyle(el).cursor !== 'pointer' && !hasTip) continue;
    }
    seen.add(el);

    counter += 1;
    const colHeader = getTableColumnHeader(el);
    const role = implicitRole(el) || (!isExplicitInteractive ? 'button' : null);
    const label = getLabelText(el);
    const ariaLabel = el.getAttribute('aria-label')?.trim() || null;
    const labelledBy = getAriaLabelledBy(el);
    const placeholder = el.getAttribute('placeholder')?.trim() || null;
    const inputType = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : null;
    const rawText = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
    const text = rawText ? rawText.slice(0, 200) : null;
    const titleAttr = (
      el.getAttribute('title')
      || el.getAttribute('data-original-title')
      || el.getAttribute('mattooltip')
      || el.getAttribute('data-tooltip')
    )?.trim() || null;
    const altAttr = el.getAttribute('alt')?.trim() || null;
    const buttonVal = (tag === 'input' && ['submit', 'button', 'reset'].includes(inputType || ''))
      ? (el.getAttribute('value')?.trim() || null)
      : null;

    const accessibleName = ariaLabel || labelledBy || label || text || buttonVal || titleAttr || altAttr || colHeader || null;
    const isDisabled = Boolean(el.disabled) || el.getAttribute('aria-disabled') === 'true';

    let isChecked = null;
    if (role === 'checkbox' || role === 'radio' || role === 'switch') {
      if (typeof el.checked === 'boolean') {
        isChecked = el.checked;
      } else if (el.hasAttribute('aria-checked')) {
        isChecked = el.getAttribute('aria-checked') === 'true';
      }
    }

    let selectedValue = null;
    let options = [];
    if (tag === 'select') {
      options = Array.from(el.options).map(o => (o.textContent || o.label || o.value || '').trim()).filter(Boolean);
      const selOpt = el.options[el.selectedIndex];
      selectedValue = selOpt ? (selOpt.textContent || selOpt.value || '').trim() : null;
    } else if (role === 'combobox') {
      const ngSel = el.closest('ng-select');
      if (ngSel) {
        const valEl = ngSel.querySelector('.ng-value-label, .ng-value');
        if (valEl) {
          const valTxt = (valEl.innerText || valEl.textContent || '').replace(/×/g, '').replace(/\s+/g, ' ').trim();
          if (valTxt) selectedValue = valTxt;
        }
      }
    }

    const rect = el.getBoundingClientRect();
    const safeAttrs = {};
    const attrName = el.getAttribute('name')?.trim();
    if (attrName) safeAttrs.name = attrName;
    if (tag === 'a') {
      const href = el.getAttribute('href')?.trim();
      if (href && !href.toLowerCase().startsWith('javascript:')) safeAttrs.href = href.slice(0, 200);
    }
    if (el.hasAttribute('required') || el.getAttribute('aria-required') === 'true') safeAttrs.required = true;
    if (el.hasAttribute('readonly') || el.getAttribute('aria-readonly') === 'true') safeAttrs.readonly = true;
    if ((tag === 'input' && inputType !== 'password' && inputType !== 'checkbox' && inputType !== 'radio' && inputType !== 'submit' && inputType !== 'button') || tag === 'textarea') {
      const curVal = (el.value || '').trim();
      if (curVal) safeAttrs.current_value = curVal.slice(0, 100);
    }
    const expanded = el.getAttribute('aria-expanded');
    if (expanded === 'true' || expanded === 'false') safeAttrs.expanded = (expanded === 'true');
    if (titleAttr) safeAttrs.title = titleAttr;
    if (colHeader) safeAttrs.column = colHeader;

    let contextHint = null;
    const container = el.closest('tr, li, article, section, form, [role="row"], [role="dialog"], [role="region"]');
    if (container) {
      if (container.tagName.toLowerCase() === 'tr' || container.getAttribute('role') === 'row') {
        const cells = Array.from(container.querySelectorAll('td, [role="cell"]'));
        for (const cell of cells) {
          const cellText = (cell.innerText || cell.textContent || '').replace(/\s+/g, ' ').trim();
          // Skip row-index numbers like "1", "2" and skip the element's own text
          if (cellText && !/^\d+$/.test(cellText) && cellText !== text) {
            // Take first line (e.g. "Enquiry" instead of "Enquiry Owned by you")
            const firstLine = (cell.innerText || cell.textContent || '').split('\n').map(s => s.trim()).find(Boolean) || cellText;
            if (firstLine && firstLine.length <= 80) {
              contextHint = firstLine;
              break;
            }
          }
        }
      } else {
        const heading = container.querySelector('h1, h2, h3, h4, legend, th, td');
        const hintTxt = heading ? (heading.innerText || heading.textContent || '').replace(/\s+/g, ' ').trim() : '';
        if (hintTxt && hintTxt !== text && hintTxt.length <= 80) {
          contextHint = hintTxt;
        }
      }
    }

    results.push({
      ref_id: `e${counter}`,
      tag,
      role,
      accessible_name: accessibleName,
      label,
      placeholder,
      text,
      input_type: inputType,
      is_visible: true,
      is_enabled: !isDisabled,
      is_checked: isChecked,
      selected_value: selectedValue,
      options,
      attributes: safeAttrs,
      context_hint: contextHint,
      dom_path: buildDomPath(el),
      bounding_box: {
        x: Math.round(rect.x * 100) / 100,
        y: Math.round(rect.y * 100) / 100,
        width: Math.round(rect.width * 100) / 100,
        height: Math.round(rect.height * 100) / 100,
      },
    });
  }
  return results;
}
"""

_FIND_CONTAINER_PATHS_JS = r"""
(containerText) => {
  const needle = containerText.trim().toLowerCase();
  if (!needle) return [];

  const isVisible = (el) => {
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden') return false;
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  };

  const buildDomPath = (el) => {
    const segments = [];
    let cur = el;
    while (cur && cur.nodeType === Node.ELEMENT_NODE) {
      const tag = cur.tagName.toLowerCase();
      if (tag === 'html') { segments.unshift('html'); break; }
      if (tag === 'body') { segments.unshift('body'); break; }
      let index = 1;
      let sib = cur.previousElementSibling;
      while (sib) {
        if (sib.tagName === cur.tagName) index++;
        sib = sib.previousElementSibling;
      }
      segments.unshift(`${tag}:nth-of-type(${index})`);
      cur = cur.parentElement;
    }
    return segments.join(' > ');
  };

  const containerSelector = 'tr, li, article, section, form, [role="row"], [role="listitem"], [role="dialog"], [role="region"], [data-card], div';
  const candidates = [];
  for (const el of document.querySelectorAll(containerSelector)) {
    if (!isVisible(el)) continue;
    const txt = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim().toLowerCase();
    if (!txt.includes(needle)) continue;
    candidates.push(el);
  }

  // Keep only innermost matching containers (exclude ancestors that contain another matching container)
  const innermost = candidates.filter(
    el => !candidates.some(other => other !== el && el.contains(other))
  );

  // Lift to nearest semantic row/card/dialog, or closest ancestor containing interactive controls
  const interactiveSel = 'a[href], button, input, select, textarea, [role="button"], [role="link"], [role="textbox"], [role="combobox"], [role="checkbox"], [role="radio"], [role="menuitem"], [role="tab"]';
  const lifted = [];
  const seen = new Set();
  for (const el of innermost) {
    let target = el.closest('tr, li, article, section, form, [role="row"], [role="listitem"], [role="dialog"], [role="region"]');
    if (!target) {
      let cur = el;
      while (cur && cur !== document.body && cur !== document.documentElement) {
        if (cur.querySelector(interactiveSel)) {
          target = cur;
          break;
        }
        cur = cur.parentElement;
      }
      if (!target) target = el.parentElement || el;
    }
    if (!seen.has(target)) {
      seen.add(target);
      lifted.push(buildDomPath(target));
    }
  }
  return lifted;
}
"""

_NODE_ID_ATTR = "data-browser-agent-tmp-id"


class BrowserController:
    """Controlled asynchronous Playwright Chromium browser controller."""

    def __init__(
        self,
        config: Optional[Union[AppConfig, NavFormsConfig]] = None,
        *,
        headless: Optional[bool] = None,
        slow_mo: Optional[int] = None,
        browser_channel: Optional[str] = None,
        authorized_urls: Optional[Sequence[str]] = None,
        allow_subdomains: bool = False,
        default_timeout_ms: float = 15_000.0,
        dialog_confirmation_callback: Optional[DialogConfirmationCallback] = None,
        secrets: Optional[Sequence[str]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        nav_cfg: Optional[NavFormsConfig] = None
        resolved_secrets: list[str] = [s for s in (secrets or ()) if s]

        if isinstance(config, AppConfig):
            nav_cfg = config.navforms
            resolved_secrets.extend(config.get_secret_values())
        elif isinstance(config, NavFormsConfig):
            nav_cfg = config
            if config.password is not None:
                val = config.password.get_secret_value()
                if val:
                    resolved_secrets.append(val)

        self._nav_config = nav_cfg
        self._headless = headless if headless is not None else (nav_cfg.headless if nav_cfg else True)
        self._slow_mo = slow_mo if slow_mo is not None else (nav_cfg.slow_mo if nav_cfg else 0)
        self._browser_channel = (
            browser_channel
            if browser_channel is not None
            else (nav_cfg.browser_channel if nav_cfg else None)
        )
        self._default_timeout_ms = default_timeout_ms
        self._secrets = resolved_secrets
        self._dialog_confirmation_callback = dialog_confirmation_callback
        self._logger = logger or configure_logging(
            config if isinstance(config, AppConfig) else None
        )

        auth_list: list[str] = []
        if nav_cfg and nav_cfg.url:
            auth_list.append(nav_cfg.url)
        if authorized_urls:
            auth_list.extend(authorized_urls)
        self._navigation_policy = NavigationPolicy(auth_list, allow_subdomains=allow_subdomains)

        self._playwright: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._pages: list[Page] = []
        self._active_page: Optional[Page] = None
        self._previous_active_page: Optional[Page] = None
        self._closing_blocked_pages: set[Page] = set()

        self._is_launched = False
        self._is_connected = False
        self._last_error: Optional[str] = None
        self._recent_dialogs: list[DialogRecord] = []
        self._element_registry: dict[str, DOMElementSnapshot] = {}
        self._registry_url: str = ""
        self._background_tasks: set[asyncio.Task[Any]] = set()

    @property
    def navigation_policy(self) -> NavigationPolicy:
        """Return the active navigation security policy."""
        return self._navigation_policy

    @property
    def is_running(self) -> bool:
        """Return True when the browser is launched and connected."""
        return self._is_launched and self._is_connected

    @property
    def browser_channel(self) -> Optional[str]:
        """Configured Playwright browser channel (e.g. 'chrome' or None for Chromium)."""
        return self._browser_channel

    @property
    def browser_display_name(self) -> str:
        """Human-readable name for the browser being launched."""
        if self._browser_channel == "chrome":
            return "Google Chrome"
        if self._browser_channel:
            return f"Chromium ({self._browser_channel})"
        return "Chromium"

    async def __aenter__(self) -> "BrowserController":
        await self.launch()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Lifecycle & State
    # ------------------------------------------------------------------

    async def _create_context_and_page(self) -> None:
        """Create a clean BrowserContext with security guards and open a fresh page."""
        if self._browser is None:
            raise BrowserCrashError("Browser is not launched.")
        self._context = await self._browser.new_context()
        self._context.set_default_timeout(self._default_timeout_ms)
        self._context.set_default_navigation_timeout(self._default_timeout_ms)
        self._context.on("page", self._on_new_page)
        await self._context.route("**/*", self._handle_route)

        page = await self._context.new_page()
        self._register_page(page, make_active=True)

    async def launch(self) -> BrowserState:
        """Launch Chromium, initialize a browser context, and open an initial page."""
        if self._is_launched and self._is_connected and self._active_page and not self._active_page.is_closed():
            return await self.get_state()

        try:
            self._playwright = await async_playwright().start()
            launch_kwargs: dict[str, Any] = {
                "headless": self._headless,
                "slow_mo": self._slow_mo,
            }
            if self._browser_channel:
                launch_kwargs["channel"] = self._browser_channel
            self._browser = await self._playwright.chromium.launch(**launch_kwargs)
            self._browser.on("disconnected", self._on_browser_disconnected)

            await self._create_context_and_page()

            self._is_launched = True
            self._is_connected = True
            self._last_error = None
            self._logger.info(
                "Launched %s browser (channel=%s, headless=%s, slow_mo=%dms)",
                self.browser_display_name,
                self._browser_channel or "bundled",
                self._headless,
                self._slow_mo,
            )
            return await self.get_state()
        except Exception as exc:
            await self.close()
            safe = redact_secrets(str(exc), self._secrets)
            self._last_error = safe
            raise BrowserLaunchError(
                f"Failed to launch {self.browser_display_name} browser: {safe}"
            ) from exc

    async def start_fresh_session(self) -> BrowserState:
        """Reset to a clean browser context and fresh tab while keeping the browser open."""
        if not self.is_running:
            return await self.launch()

        if self._background_tasks:
            for task in list(self._background_tasks):
                task.cancel()
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
            self._background_tasks.clear()

        try:
            if self._context is not None:
                await self._context.close()
        except Exception:
            pass

        self._context = None
        self._pages.clear()
        self._active_page = None
        self._previous_active_page = None
        self._closing_blocked_pages.clear()
        self._element_registry.clear()
        self._registry_url = ""
        self._recent_dialogs.clear()
        self._last_error = None

        await self._create_context_and_page()
        self._logger.info("Opened fresh browser context and tab for new instruction.")
        return await self.get_state()

    async def close(self) -> None:
        """Close open pages, context, browser, and Playwright cleanly."""
        if self._background_tasks:
            for task in list(self._background_tasks):
                task.cancel()
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
            self._background_tasks.clear()

        try:
            if self._context is not None:
                await self._context.close()
        except Exception:
            pass
        try:
            if self._browser is not None:
                await self._browser.close()
        except Exception:
            pass
        try:
            if self._playwright is not None:
                await self._playwright.stop()
        except Exception:
            pass

        self._context = None
        self._browser = None
        self._playwright = None
        self._pages.clear()
        self._active_page = None
        self._element_registry.clear()
        self._registry_url = ""
        self._is_launched = False
        self._is_connected = False
        self._logger.info("Browser closed cleanly.")

    async def get_state(self) -> BrowserState:
        """Return non-sensitive current browser state (never exposes cookies or passwords)."""
        tabs: list[TabInfo] = []
        active_index = 0
        current_url = ""
        page_title = ""

        for idx, p in enumerate(self._pages):
            closed = p.is_closed()
            url = "" if closed else (p.url or "")
            title = ""
            if not closed:
                try:
                    title = await p.title()
                except Exception:
                    title = ""
            is_active = p is self._active_page and not closed
            if is_active:
                active_index = idx
                current_url = url
                page_title = title
            tabs.append(
                TabInfo(
                    index=idx,
                    url=url,
                    title=title,
                    is_active=is_active,
                    is_closed=closed,
                )
            )

        return BrowserState(
            is_launched=self._is_launched,
            is_connected=self._is_connected,
            current_url=current_url,
            page_title=page_title,
            active_tab_index=active_index,
            tabs=tabs,
            recent_dialogs=list(self._recent_dialogs[-20:]),
            indexed_element_count=len(self._element_registry),
            last_error=self._last_error,
        )

    async def switch_to_tab(self, index: int) -> ActionExecutionResult:
        """Switch the active page focus to an open authorized tab by index."""
        self._ensure_browser_connected()
        if index < 0 or index >= len(self._pages):
            raise ActionValidationError(f"Tab index {index} is out of range.")
        target = self._pages[index]
        if target.is_closed():
            raise PageClosedError(f"Tab {index} is already closed.")

        self._active_page = target
        await target.bring_to_front()
        self._element_registry.clear()
        url = target.url or ""
        title = await self._safe_title(target)
        return ActionExecutionResult(
            success=True,
            action="switch_to_tab",
            url=url,
            page_title=title,
            message=f"Switched to tab {index} ({url}).",
            details={"tab_index": index},
        )

    async def recover_page(self) -> BrowserState:
        """Open a fresh page inside the existing BrowserContext after an unexpected page closure."""
        self._ensure_browser_connected()
        if self._context is None:
            raise BrowserCrashError("Browser context is unavailable; browser relaunch required.")
        page = await self._context.new_page()
        self._register_page(page, make_active=True)
        self._element_registry.clear()
        self._last_error = None
        return await self.get_state()

    # ------------------------------------------------------------------
    # Event Handlers & Security Guards
    # ------------------------------------------------------------------

    def _on_browser_disconnected(self, _browser: Browser) -> None:
        self._is_connected = False
        self._last_error = "Browser process disconnected unexpectedly."
        self._logger.warning("Chromium browser disconnected.")

    def _register_page(self, page: Page, *, make_active: bool = False) -> None:
        already_registered = page in self._pages
        if not already_registered:
            self._pages.append(page)
        if make_active or self._active_page is None or self._active_page.is_closed():
            if self._active_page is not None and self._active_page is not page and not self._active_page.is_closed():
                self._previous_active_page = self._active_page
            self._active_page = page

        if already_registered:
            return

        page.on("close", lambda _p: self._on_page_closed(page))
        page.on("crash", lambda _p: self._on_page_crash(page))
        page.on("dialog", lambda dialog: self._schedule_task(self._on_dialog(dialog)))
        page.on("framenavigated", lambda frame: self._on_frame_navigated(page, frame))

    def _schedule_task(self, coro: Awaitable[Any]) -> None:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _on_page_closed(self, page: Page) -> None:
        if page in self._closing_blocked_pages:
            self._closing_blocked_pages.discard(page)
            return
        if page is self._active_page:
            self._element_registry.clear()
            self._last_error = "Active browser page was closed."

    def _on_page_crash(self, page: Page) -> None:
        if page is self._active_page:
            self._element_registry.clear()
            self._last_error = "Active browser page crashed."
            self._logger.error("Active browser page crashed.")

    def _on_frame_navigated(self, page: Page, frame: Frame) -> None:
        if page is self._active_page and frame == page.main_frame:
            self._element_registry.clear()
            self._registry_url = ""

    def _on_new_page(self, page: Page) -> None:
        self._register_page(page, make_active=True)
        self._schedule_task(self._enforce_popup_policy(page))

    async def _enforce_popup_policy(self, page: Page) -> None:
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=3000)
        except Exception:
            pass
        if page.is_closed():
            return
        popup_url = (page.url or "").strip()
        if popup_url and popup_url != "about:blank":
            if not self._navigation_policy.is_url_allowed(popup_url):
                self._logger.warning("Closing unauthorized popup tab: %s", popup_url)
                self._last_error = f"Blocked unauthorized popup navigation to '{popup_url}'."
                self._closing_blocked_pages.add(page)
                try:
                    await page.close()
                except Exception:
                    pass
                # Restore focus to previously active authorized page if available
                if self._previous_active_page is not None and not self._previous_active_page.is_closed():
                    self._active_page = self._previous_active_page
                else:
                    open_pages = [p for p in self._pages if not p.is_closed()]
                    if open_pages:
                        self._active_page = open_pages[-1]

    async def _handle_route(self, route: Route) -> None:
        request = route.request
        try:
            is_top_level = request.is_navigation_request() and request.frame.parent_frame is None
        except Exception:
            is_top_level = False

        if is_top_level:
            url = request.url
            if url != "about:blank" and not self._navigation_policy.is_url_allowed(url):
                self._logger.warning("Blocked unauthorized top-level navigation to %s", url)
                self._last_error = f"Blocked unauthorized navigation to '{url}'."
                await route.abort("blockedbyclient")
                return

        await route.continue_()

    async def _on_dialog(self, dialog: Dialog) -> None:
        """Handle alert/confirm/prompt/beforeunload dialogs without unsafe auto-accept."""
        raw_type = (dialog.type or "alert").lower()
        try:
            dtype = DialogType(raw_type)
        except ValueError:
            dtype = DialogType.ALERT

        message = redact_secrets(dialog.message or "", self._secrets)
        default_val = redact_secrets(dialog.default_value or "", self._secrets) if dialog.default_value else None

        if dtype == DialogType.ALERT:
            try:
                await dialog.accept()
                record = DialogRecord(
                    dialog_type=dtype,
                    message=message,
                    default_value=default_val,
                    handled_action="accepted_alert",
                    accepted=True,
                )
            except Exception as exc:
                self._logger.warning("Failed to accept alert dialog: %s", exc)
                return
        else:
            record = DialogRecord(
                dialog_type=dtype,
                message=message,
                default_value=default_val,
                handled_action="dismissed_requires_confirmation",
                accepted=False,
            )
            approved = False
            if self._dialog_confirmation_callback is not None:
                try:
                    res = self._dialog_confirmation_callback(record)
                    approved = bool(await res if inspect.isawaitable(res) else res)
                except Exception as exc:
                    self._logger.warning("Dialog confirmation callback failed: %s", exc)
                    approved = False

            try:
                if approved:
                    await dialog.accept()
                    record = record.model_copy(
                        update={"accepted": True, "handled_action": "accepted_confirmed"}
                    )
                else:
                    await dialog.dismiss()
            except Exception as exc:
                self._logger.warning("Failed to resolve dialog: %s", exc)
                return

        self._recent_dialogs.append(record)
        if len(self._recent_dialogs) > 50:
            self._recent_dialogs = self._recent_dialogs[-50:]

    # ------------------------------------------------------------------
    # Inspection Helpers for Perception & Dynamic Element References
    # ------------------------------------------------------------------

    async def get_aria_snapshot(self) -> str:
        """Return Playwright's YAML accessibility snapshot for the active page."""
        page = self._require_active_page()
        try:
            return await page.locator("body").aria_snapshot()
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "get_aria_snapshot") from exc

    async def capture_interactive_elements(self) -> list[DOMElementSnapshot]:
        """Index visible interactive DOM elements and assign dynamic ``ref_id`` references."""
        page = self._require_active_page()
        try:
            raw_items: list[dict[str, Any]] = await page.evaluate(_DOM_INDEX_JS)
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "capture_interactive_elements") from exc

        snapshots = [DOMElementSnapshot.model_validate(item) for item in raw_items]
        self._element_registry = {snap.ref_id: snap for snap in snapshots}
        self._registry_url = page.url or ""
        return snapshots

    async def extract_visible_text(self, *, max_chars: int = 3000) -> str:
        """Extract compact visible text from the active page, ignoring hidden nodes."""
        page = self._require_active_page()
        if max_chars <= 0:
            raise ActionValidationError("max_chars must be positive.")
        try:
            text: str = await page.evaluate(
                """(limit) => {
                  const body = document.body;
                  if (!body) return '';
                  const walker = document.createTreeWalker(
                    body,
                    NodeFilter.SHOW_TEXT,
                    {
                      acceptNode: (node) => {
                        if (!node.nodeValue || !node.nodeValue.trim()) return NodeFilter.FILTER_REJECT;
                        const el = node.parentElement;
                        if (!el) return NodeFilter.FILTER_REJECT;
                        const tag = el.tagName.toLowerCase();
                        if (['script', 'style', 'noscript', 'template', 'svg'].includes(tag)) {
                          return NodeFilter.FILTER_REJECT;
                        }
                        if (el.closest('[hidden], [aria-hidden="true"]')) return NodeFilter.FILTER_REJECT;
                        const style = window.getComputedStyle(el);
                        if (!style || style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity) === 0) {
                          return NodeFilter.FILTER_REJECT;
                        }
                        const rect = el.getBoundingClientRect();
                        if (rect.width === 0 && rect.height === 0) return NodeFilter.FILTER_REJECT;
                        return NodeFilter.FILTER_ACCEPT;
                      }
                    }
                  );
                  const chunks = [];
                  let total = 0;
                  let cur;
                  while ((cur = walker.nextNode())) {
                    const txt = cur.nodeValue.replace(/\\s+/g, ' ').trim();
                    if (!txt) continue;
                    if (chunks.length > 0 && chunks[chunks.length - 1] === txt) continue;
                    chunks.push(txt);
                    total += txt.length + 1;
                    if (total >= limit) break;
                  }
                  const joined = chunks.join(' ').trim();
                  return joined.length > limit ? joined.slice(0, limit) : joined;
                }""",
                max_chars,
            )
            return text or ""
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "extract_visible_text") from exc

    async def click_coordinates(
        self,
        x: float,
        y: float,
        *,
        description: str = "visual coordinate fallback",
    ) -> ActionExecutionResult:
        """Click viewport coordinates strictly as a last-resort visual fallback."""
        page = self._require_active_page()
        if x < 0 or y < 0:
            raise ActionValidationError(f"Coordinates must be non-negative: ({x}, {y}).")
        viewport = page.viewport_size
        if viewport and (x > viewport["width"] or y > viewport["height"]):
            raise ActionValidationError(
                f"Coordinates ({x}, {y}) exceed viewport bounds ({viewport['width']}x{viewport['height']})."
            )
        self._logger.warning(
            "Executing unverified visual coordinate fallback click at (%.1f, %.1f) for %s",
            x,
            y,
            description,
        )
        try:
            await page.mouse.click(float(x), float(y))
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "click_coordinates") from exc

        return ActionExecutionResult(
            success=True,
            action="click_coordinates",
            url=page.url or "",
            page_title=await self._safe_title(page),
            message=f"Clicked visual coordinates ({x:.1f}, {y:.1f}) for {description}.",
            details={"x": x, "y": y, "unverified_visual_fallback": True},
        )

    # ------------------------------------------------------------------
    # Controlled Browser Interaction Tools (14 public methods)
    # ------------------------------------------------------------------

    async def navigate(self, url: str) -> ActionExecutionResult:
        """Navigate the active page to an authorized URL."""
        page = self._require_active_page()
        validated_url = self._navigation_policy.validate_url(url)
        previous_url = page.url or ""

        try:
            await page.goto(validated_url, wait_until="domcontentloaded")
            # Allow SPA hash routes brief hydration time when body starts empty
            try:
                await page.wait_for_function(
                    "() => document.body && document.body.innerText.trim().length > 0",
                    timeout=2000,
                )
            except Exception:
                pass
        except Exception as exc:
            if "ERR_BLOCKED_BY_CLIENT" in str(exc) or (
                (page.url or "").startswith("chrome-error://")
                and self._last_error
                and "Blocked unauthorized navigation" in self._last_error
            ):
                await self._restore_previous_authorized_page(page, previous_url)
                raise UnauthorizedNavigationError(
                    f"Navigation to '{validated_url}' was blocked by navigation security policy."
                ) from exc
            raise self._wrap_playwright_error(exc, "navigate") from exc

        final_url = page.url or validated_url
        if not self._navigation_policy.is_url_allowed(final_url):
            await self._restore_previous_authorized_page(page, previous_url)
            raise UnauthorizedNavigationError(
                f"Navigation landed on unauthorized URL '{final_url}'."
            )

        self._element_registry.clear()
        self._registry_url = ""
        title = await self._safe_title(page)
        return ActionExecutionResult(
            success=True,
            action="navigate",
            url=final_url,
            page_title=title,
            message=f"Navigated to {final_url}.",
        )

    async def _restore_previous_authorized_page(self, page: Page, previous_url: str) -> None:
        """Attempt to restore the previous authorized page if a blocked redirect stranded Chromium."""
        try:
            if (page.url or "").startswith("chrome-error://") or not self._navigation_policy.is_url_allowed(page.url or ""):
                if previous_url and self._navigation_policy.is_url_allowed(previous_url):
                    await page.goto(previous_url, wait_until="domcontentloaded")
        except Exception:
            pass

    async def click(
        self,
        element_reference: Union[ElementReference, str, Mapping[str, Any]],
    ) -> ActionExecutionResult:
        """Click an element resolved via dynamic or semantic reference."""
        page = self._require_active_page()
        locator, desc = await self._resolve_locator(element_reference, action_kind="click")
        try:
            await locator.scroll_into_view_if_needed()
            await locator.click()
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "click") from exc

        return ActionExecutionResult(
            success=True,
            action="click",
            url=page.url or "",
            page_title=await self._safe_title(page),
            message=f"Clicked {desc}.",
        )

    async def wait_for_settle(self, *, delay_seconds: float = 0.25) -> None:
        """Wait briefly for async click handlers, fetch calls, or SPA reloads to settle."""
        page = self._require_active_page()
        try:
            await page.wait_for_load_state("domcontentloaded", timeout=1500)
        except Exception:
            pass
        try:
            await page.wait_for_load_state("networkidle", timeout=1200)
        except Exception:
            pass
        await asyncio.sleep(delay_seconds)

    async def fill(
        self,
        element_reference: Union[ElementReference, str, Mapping[str, Any]],
        value: Union[str, SecretStr],
        *,
        is_secret: bool = False,
    ) -> ActionExecutionResult:
        """Fill a text field resolved via dynamic or semantic reference."""
        page = self._require_active_page()
        raw_value = value.get_secret_value() if isinstance(value, SecretStr) else value
        secret_mode = is_secret or isinstance(value, SecretStr)
        if not isinstance(raw_value, str):
            raise ActionValidationError("fill value must be a string or SecretStr.")

        locator, desc = await self._resolve_locator(element_reference, action_kind="fill")
        try:
            await locator.scroll_into_view_if_needed()
            is_editable = await locator.evaluate(
                """(el) => {
                  const tag = el.tagName.toLowerCase();
                  return tag === 'input' || tag === 'textarea' || el.isContentEditable;
                }"""
            )
            if not is_editable:
                inner_input = locator.locator('input:not([type="hidden"]), textarea').first
                if await inner_input.count() == 1:
                    locator = inner_input
            await locator.fill(raw_value)
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "fill") from exc

        display_val = "***REDACTED***" if secret_mode else repr(raw_value)
        return ActionExecutionResult(
            success=True,
            action="fill",
            url=page.url or "",
            page_title=await self._safe_title(page),
            message=f"Filled {desc} with {display_val}.",
            details={"is_secret": secret_mode},
        )

    async def fill_configured_credential(
        self,
        element_reference: Union[ElementReference, str, Mapping[str, Any]],
        field: str,
    ) -> ActionExecutionResult:
        """Fill email or password directly from NavFormsConfig without exposing it to callers/LLM."""
        if self._nav_config is None:
            raise ActionValidationError("NavFormsConfig is not available on BrowserController.")
        email, password = self._nav_config.get_credentials()
        normalized = field.strip().lower()
        if normalized == "email":
            return await self.fill(element_reference, email, is_secret=False)
        if normalized == "password":
            return await self.fill(element_reference, SecretStr(password), is_secret=True)
        raise ActionValidationError(f"Unsupported credential field: {field!r}. Expected 'email' or 'password'.")

    async def select_option(
        self,
        element_reference: Union[ElementReference, str, Mapping[str, Any]],
        value: str,
    ) -> ActionExecutionResult:
        """Select an option from a native <select> or custom ARIA/SPA dropdown."""
        page = self._require_active_page()
        if not isinstance(value, str) or not value:
            raise ActionValidationError("select_option requires a non-empty option value or label.")

        locator, desc = await self._resolve_locator(element_reference, action_kind="select_option")
        try:
            await locator.scroll_into_view_if_needed()
            tag = await locator.evaluate("el => el.tagName.toLowerCase()")
            if tag == "select":
                selected = await locator.select_option(value=value)
                if not selected:
                    selected = await locator.select_option(label=value)
            else:
                # Custom SPA dropdown (ng-select, role="combobox", button, div, etc.)
                is_expanded = await locator.evaluate(
                    """(el) => {
                      const own = el.getAttribute('aria-expanded');
                      if (own === 'true') return true;
                      const ng = el.closest('ng-select');
                      if (ng && ng.classList.contains('ng-select-opened')) return true;
                      return false;
                    }"""
                )
                if not is_expanded:
                    await locator.click()
                    await asyncio.sleep(0.3)

                option_loc = page.locator(
                    '[role="option"], [role="menuitem"], .ng-option, [role="listbox"] li, .dropdown-item, .mat-option, .ant-select-item-option, .p-dropdown-item, ul li'
                ).filter(has_text=value)
                count = await option_loc.count()
                visible_matches: list[Locator] = []
                for i in range(count):
                    cand = option_loc.nth(i)
                    if await cand.is_visible():
                        visible_matches.append(cand)
                if not visible_matches:
                    role_opt = page.get_by_role("option", name=value)
                    for i in range(await role_opt.count()):
                        cand = role_opt.nth(i)
                        if await cand.is_visible():
                            visible_matches.append(cand)
                if not visible_matches:
                    raise ElementNotFoundError(
                        f"Dropdown option {value!r} was not found after opening {desc}."
                    )
                chosen = visible_matches[0]
                chosen_text = (await chosen.inner_text()).strip() or value
                if len(visible_matches) > 1:
                    for cand in visible_matches:
                        txt = (await cand.inner_text()).strip()
                        if txt.lower() == value.strip().lower():
                            chosen = cand
                            chosen_text = txt
                            break
                await chosen.click()
                selected = [chosen_text]
        except BrowserError:
            raise
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "select_option") from exc

        return ActionExecutionResult(
            success=True,
            action="select_option",
            url=page.url or "",
            page_title=await self._safe_title(page),
            message=f"Selected option {value!r} on {desc}.",
            details={"selected": selected},
        )

    async def check(
        self,
        element_reference: Union[ElementReference, str, Mapping[str, Any]],
    ) -> ActionExecutionResult:
        """Check a checkbox or radio control."""
        page = self._require_active_page()
        locator, desc = await self._resolve_locator(element_reference, action_kind="check")
        try:
            await locator.scroll_into_view_if_needed()
            await locator.check()
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "check") from exc

        return ActionExecutionResult(
            success=True,
            action="check",
            url=page.url or "",
            page_title=await self._safe_title(page),
            message=f"Checked {desc}.",
        )

    async def uncheck(
        self,
        element_reference: Union[ElementReference, str, Mapping[str, Any]],
    ) -> ActionExecutionResult:
        """Uncheck a checkbox control."""
        page = self._require_active_page()
        locator, desc = await self._resolve_locator(element_reference, action_kind="uncheck")
        try:
            await locator.scroll_into_view_if_needed()
            await locator.uncheck()
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "uncheck") from exc

        return ActionExecutionResult(
            success=True,
            action="uncheck",
            url=page.url or "",
            page_title=await self._safe_title(page),
            message=f"Unchecked {desc}.",
        )

    async def press(
        self,
        element_reference: Optional[Union[ElementReference, str, Mapping[str, Any]]],
        key: str,
    ) -> ActionExecutionResult:
        """Press a keyboard key on an element (or the active page if element_reference is None)."""
        page = self._require_active_page()
        if not isinstance(key, str) or not key.strip():
            raise ActionValidationError("press requires a non-empty key string.")

        if element_reference is None:
            try:
                await page.keyboard.press(key)
            except Exception as exc:
                raise self._wrap_playwright_error(exc, "press") from exc
            desc = "active page"
        else:
            locator, desc = await self._resolve_locator(element_reference, action_kind="press")
            try:
                await locator.scroll_into_view_if_needed()
                await locator.press(key)
            except Exception as exc:
                raise self._wrap_playwright_error(exc, "press") from exc

        return ActionExecutionResult(
            success=True,
            action="press",
            url=page.url or "",
            page_title=await self._safe_title(page),
            message=f"Pressed key {key!r} on {desc}.",
        )

    async def scroll(
        self,
        direction: Union[ScrollDirection, str],
        *,
        amount: int = 600,
    ) -> ActionExecutionResult:
        """Scroll the viewport in a controlled direction."""
        page = self._require_active_page()
        try:
            dir_enum = ScrollDirection.coerce(direction)
        except ValueError as exc:
            raise ActionValidationError(str(exc)) from exc

        if amount <= 0:
            raise ActionValidationError("Scroll amount must be positive.")

        try:
            if dir_enum == ScrollDirection.DOWN:
                await page.evaluate("(dy) => window.scrollBy(0, dy)", amount)
            elif dir_enum == ScrollDirection.UP:
                await page.evaluate("(dy) => window.scrollBy(0, -dy)", amount)
            elif dir_enum == ScrollDirection.RIGHT:
                await page.evaluate("(dx) => window.scrollBy(dx, 0)", amount)
            elif dir_enum == ScrollDirection.LEFT:
                await page.evaluate("(dx) => window.scrollBy(-dx, 0)", amount)
            elif dir_enum == ScrollDirection.TOP:
                await page.evaluate("() => window.scrollTo(0, 0)")
            elif dir_enum == ScrollDirection.BOTTOM:
                await page.evaluate("() => window.scrollTo(0, document.body.scrollHeight)")
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "scroll") from exc

        return ActionExecutionResult(
            success=True,
            action="scroll",
            url=page.url or "",
            page_title=await self._safe_title(page),
            message=f"Scrolled {dir_enum.value}.",
            details={"direction": dir_enum.value},
        )

    async def wait(self, seconds: float) -> ActionExecutionResult:
        """Pause execution for a bounded number of seconds (0 < seconds <= 30)."""
        page = self._require_active_page()
        if not isinstance(seconds, (int, float)) or seconds <= 0 or seconds > 30.0:
            raise ActionValidationError("wait seconds must be > 0 and <= 30.")

        await asyncio.sleep(float(seconds))
        return ActionExecutionResult(
            success=True,
            action="wait",
            url=page.url or "",
            page_title=await self._safe_title(page),
            message=f"Waited {seconds:.2f}s.",
        )

    async def take_screenshot(
        self,
        *,
        full_page: bool = False,
        path: Optional[Union[str, Path]] = None,
    ) -> bytes:
        """Capture a PNG screenshot of the active page."""
        page = self._require_active_page()
        try:
            data = await page.screenshot(full_page=full_page, type="png")
            if path is not None:
                out_path = Path(path)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(data)
            return data
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "take_screenshot") from exc

    async def go_back(self) -> ActionExecutionResult:
        """Navigate back in browser history within authorized origins."""
        page = self._require_active_page()
        try:
            await page.go_back(wait_until="domcontentloaded")
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "go_back") from exc

        final_url = page.url or ""
        if final_url and final_url != "about:blank" and not self._navigation_policy.is_url_allowed(final_url):
            raise UnauthorizedNavigationError(
                f"go_back landed on unauthorized URL '{final_url}'."
            )

        self._element_registry.clear()
        return ActionExecutionResult(
            success=True,
            action="go_back",
            url=final_url,
            page_title=await self._safe_title(page),
            message=f"Navigated back to {final_url}.",
        )

    async def reload(self) -> ActionExecutionResult:
        """Reload the active page."""
        page = self._require_active_page()
        try:
            await page.reload(wait_until="domcontentloaded")
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "reload") from exc

        self._element_registry.clear()
        return ActionExecutionResult(
            success=True,
            action="reload",
            url=page.url or "",
            page_title=await self._safe_title(page),
            message=f"Reloaded {page.url or ''}.",
        )

    async def get_current_url(self) -> str:
        """Return the active page's current URL."""
        page = self._require_active_page()
        return page.url or ""

    async def get_element_value(
        self,
        element_reference: Union[ElementReference, str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Safely inspect an element's current non-secret value/checked/selected state."""
        self._require_active_page()
        locator, _ = await self._resolve_locator(element_reference, action_kind="fill")
        try:
            info: dict[str, Any] = await locator.evaluate(
                """(el) => {
                  const tag = el.tagName.toLowerCase();
                  const inputType = tag === 'input' ? (el.getAttribute('type') || 'text').toLowerCase() : null;
                  const isPassword = (tag === 'input' && inputType === 'password');
                  let value = null;
                  if (!isPassword && ('value' in el)) {
                    value = String(el.value ?? '');
                  }
                  const checked = (typeof el.checked === 'boolean') ? el.checked : null;
                  const innerText = (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim();
                  return {
                    tag,
                    input_type: inputType,
                    is_password: isPassword,
                    has_non_empty_value: isPassword ? Boolean(el.value && el.value.length > 0) : Boolean(value),
                    value: isPassword ? '***REDACTED***' : value,
                    checked,
                    inner_text: isPassword ? '' : innerText,
                  };
                }"""
            )
            return info
        except Exception as exc:
            raise self._wrap_playwright_error(exc, "get_element_value") from exc

    async def execute_action(
        self,
        action: Union[BrowserAction, Mapping[str, Any]],
    ) -> Union[ActionExecutionResult, bytes, str, None]:
        """Validate and dispatch a structured ``BrowserAction``."""
        try:
            cmd = action if isinstance(action, BrowserAction) else BrowserAction.model_validate(action)
        except Exception as exc:
            raise ActionValidationError(f"Invalid browser action: {exc}") from exc

        if cmd.action == BrowserActionType.NAVIGATE:
            return await self.navigate(cmd.url or "")
        if cmd.action == BrowserActionType.CLICK:
            return await self.click(cmd.element)  # type: ignore[arg-type]
        if cmd.action == BrowserActionType.FILL:
            return await self.fill(cmd.element, cmd.value or "", is_secret=cmd.is_secret)  # type: ignore[arg-type]
        if cmd.action == BrowserActionType.SELECT_OPTION:
            return await self.select_option(cmd.element, cmd.value or "")  # type: ignore[arg-type]
        if cmd.action == BrowserActionType.CHECK:
            return await self.check(cmd.element)  # type: ignore[arg-type]
        if cmd.action == BrowserActionType.UNCHECK:
            return await self.uncheck(cmd.element)  # type: ignore[arg-type]
        if cmd.action == BrowserActionType.PRESS:
            return await self.press(cmd.element, cmd.key or "")
        if cmd.action == BrowserActionType.SCROLL:
            return await self.scroll(cmd.direction)  # type: ignore[arg-type]
        if cmd.action == BrowserActionType.WAIT:
            return await self.wait(cmd.seconds or 0.5)
        if cmd.action == BrowserActionType.TAKE_SCREENSHOT:
            return await self.take_screenshot(full_page=cmd.full_page)
        if cmd.action == BrowserActionType.GO_BACK:
            return await self.go_back()
        if cmd.action == BrowserActionType.RELOAD:
            return await self.reload()
        if cmd.action == BrowserActionType.GET_CURRENT_URL:
            return await self.get_current_url()
        if cmd.action == BrowserActionType.CLOSE:
            await self.close()
            return ActionExecutionResult(success=True, action="close", message="Browser closed.")
        raise ActionValidationError(f"Unsupported action: {cmd.action}")

    # ------------------------------------------------------------------
    # Dynamic Locator Resolution & Strict Ambiguity Detection
    # ------------------------------------------------------------------

    async def _resolve_locator(
        self,
        raw_ref: Union[ElementReference, str, Mapping[str, Any]],
        *,
        action_kind: str,
    ) -> tuple[Locator, str]:
        page = self._require_active_page()
        try:
            ref = ElementReference.from_input(raw_ref)
        except Exception as exc:
            raise ActionValidationError(f"Invalid element reference: {exc}") from exc

        # 1. Dynamic DOM ref_id lookup
        if ref.ref_id is not None:
            return await self._resolve_dynamic_ref_id(page, ref)

        # 2. Scope resolution (optional container/region)
        scope_roots = await self._resolve_scope_roots(page, ref)

        # 3. Build candidate semantic locators per scope root (tiered when using generic text)
        primary_locators: list[Locator] = []
        fallback_locators: list[Locator] = []
        for root in scope_roots:
            primary, fallback = self._build_semantic_locators(root, ref, action_kind)
            primary_locators.extend(primary)
            fallback_locators.extend(fallback)

        # 4. Collect distinct visible DOM elements across primary tier, falling back only if empty
        matched = await self._collect_distinct_visible_matches(page, primary_locators)
        if not matched and fallback_locators:
            matched = await self._collect_distinct_visible_matches(page, fallback_locators)

        if not matched:
            raise ElementNotFoundError(f"No visible element matched {ref.describe()}.")

        if len(matched) > 1:
            if ref.index is not None:
                if ref.index >= len(matched):
                    raise ElementNotFoundError(
                        f"Element index {ref.index} out of range for {ref.describe()} "
                        f"(only {len(matched)} matches)."
                    )
                chosen_path, summary = matched[ref.index]
                return page.locator(chosen_path), f"{ref.describe()} [index={ref.index}: {summary.get('text') or summary.get('tag')}]"

            candidates_info = [info for _, info in matched]
            raise AmbiguousElementError(
                f"Ambiguous target {ref.describe()}: matched {len(matched)} distinct visible elements. "
                "Provide container_text, within_role/within_name, exact=True, ref_id, or index to disambiguate.",
                candidates=candidates_info,
            )

        chosen_path, summary = matched[0]
        return page.locator(chosen_path), f"{ref.describe()} ({summary.get('tag')})"

    async def _resolve_dynamic_ref_id(
        self,
        page: Page,
        ref: ElementReference,
    ) -> tuple[Locator, str]:
        assert ref.ref_id is not None
        snap = self._element_registry.get(ref.ref_id)
        if snap is None:
            raise ElementNotFoundError(
                f"Dynamic element reference {ref.ref_id!r} was not found in the active registry. "
                "Re-observe the page to refresh element references."
            )

        current_url = page.url or ""
        if self._registry_url and current_url != self._registry_url:
            raise DetachedElementError(
                f"Dynamic element reference {ref.ref_id!r} is stale because page navigated "
                f"from {self._registry_url!r} to {current_url!r}."
            )

        locator = page.locator(snap.dom_path)
        count = await locator.count()
        if count != 1:
            raise DetachedElementError(
                f"Dynamic element reference {ref.ref_id!r} is no longer attached uniquely (count={count})."
            )

        actual_tag = await locator.evaluate("el => el.tagName.toLowerCase()")
        if actual_tag != snap.tag:
            raise DetachedElementError(
                f"Dynamic element reference {ref.ref_id!r} changed from <{snap.tag}> to <{actual_tag}>."
            )

        if not await locator.is_visible():
            raise DetachedElementError(
                f"Dynamic element reference {ref.ref_id!r} is no longer visible."
            )

        return locator, f"ref_id={ref.ref_id!r} ({snap.accessible_name or snap.tag})"

    async def _resolve_scope_roots(
        self,
        page: Page,
        ref: ElementReference,
    ) -> list[Union[Page, Locator]]:
        roots: list[Union[Page, Locator]] = [page]

        if ref.within_role or ref.within_name:
            scoped_list: list[Union[Page, Locator]] = []
            for root in roots:
                if ref.within_role:
                    loc = root.get_by_role(
                        ref.within_role,  # type: ignore[arg-type]
                        name=ref.within_name,
                        exact=ref.exact,
                    )
                else:
                    loc = root.get_by_text(ref.within_name or "", exact=ref.exact)
                matched = await self._collect_distinct_visible_matches(page, [loc])
                if not matched:
                    raise ElementNotFoundError(
                        f"Scoping container ({ref.within_role!r}, {ref.within_name!r}) not found."
                    )
                if len(matched) > 1 and not ref.container_text:
                    raise AmbiguousElementError(
                        f"Ambiguous scoping container ({ref.within_role!r}, {ref.within_name!r}): "
                        f"matched {len(matched)} elements.",
                        candidates=[info for _, info in matched],
                    )
                for path, _ in matched:
                    scoped_list.append(page.locator(path))
            roots = scoped_list

        if ref.container_text:
            container_paths: list[str] = await page.evaluate(
                _FIND_CONTAINER_PATHS_JS, ref.container_text
            )
            if not container_paths:
                raise ElementNotFoundError(
                    f"Container containing text {ref.container_text!r} was not found."
                )
            if len(roots) == 1 and roots[0] is page:
                roots = [page.locator(path) for path in container_paths]
            else:
                filtered_roots: list[Union[Page, Locator]] = []
                for r in roots:
                    if isinstance(r, Locator):
                        filtered_roots.append(r.filter(has_text=ref.container_text))
                roots = filtered_roots or [page.locator(path) for path in container_paths]

        return roots

    def _build_semantic_locators(
        self,
        root: Union[Page, Locator],
        ref: ElementReference,
        action_kind: str,
    ) -> tuple[list[Locator], list[Locator]]:
        primary: list[Locator] = []
        fallback: list[Locator] = []

        if ref.role:
            primary.append(
                root.get_by_role(
                    ref.role,  # type: ignore[arg-type]
                    name=ref.name or ref.text,
                    exact=ref.exact,
                )
            )
            return primary, fallback

        if ref.label:
            primary.append(root.get_by_label(ref.label, exact=ref.exact))
            return primary, fallback

        if ref.placeholder:
            primary.append(root.get_by_placeholder(ref.placeholder, exact=ref.exact))
            return primary, fallback

        if ref.text:
            if action_kind in {"fill", "select_option", "check", "uncheck"}:
                primary.append(root.get_by_label(ref.text, exact=ref.exact))
                primary.append(root.get_by_placeholder(ref.text, exact=ref.exact))
                for role in ("textbox", "searchbox", "combobox", "checkbox", "radio", "spinbutton"):
                    primary.append(
                        root.get_by_role(role, name=ref.text, exact=ref.exact)  # type: ignore[arg-type]
                    )
            else:
                for role in ("button", "link", "menuitem", "tab", "checkbox", "radio", "switch", "option"):
                    primary.append(
                        root.get_by_role(role, name=ref.text, exact=ref.exact)  # type: ignore[arg-type]
                    )
                primary.append(root.get_by_label(ref.text, exact=ref.exact))
                fallback.append(root.get_by_text(ref.text, exact=ref.exact))

        return primary, fallback

    async def _collect_distinct_visible_matches(
        self,
        page: Page,
        locators: Sequence[Locator],
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return unique visible DOM paths and metadata across candidate locators."""
        seen_paths: set[str] = set()
        results: list[tuple[str, dict[str, Any]]] = []

        for loc in locators:
            try:
                count = await loc.count()
            except Exception:
                continue
            for idx in range(count):
                nth = loc.nth(idx)
                try:
                    if not await nth.is_visible():
                        continue
                    info: dict[str, Any] = await nth.evaluate(
                        """(el) => {
                          const segments = [];
                          let cur = el;
                          while (cur && cur.nodeType === Node.ELEMENT_NODE) {
                            const tag = cur.tagName.toLowerCase();
                            if (tag === 'html') { segments.unshift('html'); break; }
                            if (tag === 'body') { segments.unshift('body'); break; }
                            let index = 1;
                            let sib = cur.previousElementSibling;
                            while (sib) {
                              if (sib.tagName === cur.tagName) index++;
                              sib = sib.previousElementSibling;
                            }
                            segments.unshift(`${tag}:nth-of-type(${index})`);
                            cur = cur.parentElement;
                          }
                          return {
                            path: segments.join(' > '),
                            tag: el.tagName.toLowerCase(),
                            role: el.getAttribute('role') || null,
                            text: (el.innerText || el.textContent || '').replace(/\\s+/g, ' ').trim().slice(0, 80),
                            aria_label: el.getAttribute('aria-label') || null,
                            placeholder: el.getAttribute('placeholder') || null,
                          };
                        }"""
                    )
                except Exception:
                    continue

                dom_path = info.pop("path", None)
                if dom_path and dom_path not in seen_paths:
                    seen_paths.add(dom_path)
                    results.append((dom_path, info))

        return results

    # ------------------------------------------------------------------
    # Internal Guards & Error Translation
    # ------------------------------------------------------------------

    def _ensure_browser_connected(self) -> None:
        if not self._is_launched:
            raise BrowserCrashError("Browser is not launched. Call launch() first.")
        if not self._is_connected or (self._browser is not None and not self._browser.is_connected()):
            self._is_connected = False
            raise BrowserCrashError("Chromium browser process is disconnected or crashed.")

    def _require_active_page(self) -> Page:
        self._ensure_browser_connected()
        if self._active_page is None:
            raise PageClosedError("No active browser page exists.")
        if self._active_page.is_closed():
            raise PageClosedError("Active browser page closed unexpectedly.")
        return self._active_page

    async def _safe_title(self, page: Page) -> str:
        if page.is_closed():
            return ""
        try:
            return await page.title()
        except Exception:
            return ""

    def _wrap_playwright_error(self, exc: BaseException, action_name: str) -> BrowserError:
        safe = redact_secrets(str(exc), self._secrets)
        lowered = safe.lower()

        if isinstance(exc, PlaywrightTimeoutError) or "timeout" in lowered:
            return BrowserTimeoutError(f"Browser action '{action_name}' timed out: {safe}")
        if "strict mode violation" in lowered:
            return AmbiguousElementError(f"Ambiguous element during '{action_name}': {safe}")
        if "not attached" in lowered or "detached" in lowered:
            return DetachedElementError(f"Element detached during '{action_name}': {safe}")
        if "browser has been closed" in lowered or "target crashed" in lowered:
            self._is_connected = False
            return BrowserCrashError(f"Browser crashed or disconnected during '{action_name}': {safe}")
        if "target page, context or browser has been closed" in lowered or "page closed" in lowered:
            return PageClosedError(f"Page closed during '{action_name}': {safe}")
        return BrowserError(f"Browser action '{action_name}' failed: {safe}")
