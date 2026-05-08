import asyncio
import hashlib
from pathlib import Path
from playwright.async_api import async_playwright, Page, Locator, FrameLocator, Frame
import os
import json
import re
from typing import List, Dict, Any, Optional
import openai
from datetime import datetime
import otpauth
from dotenv import load_dotenv
from utils.token_utils import truncate_text_to_token_limit
from utils.helpers.text_verification import verify_text_on_screen
from utils.helpers.iframes_utils import (
    collect_iframe_elements,
    analyze_iframe_content,
    get_iframe_frame_by_path,
    check_and_refresh_iframe_content,
    get_iframe_page_source,
    prepare_iframe_context_for_llm,
    find_element_in_frame,
    find_element_in_frame_recursive,
    extract_element_info,
)

load_dotenv()

class AIAdhocWebAgent:
    # --- Iframe path cache ---
    _iframe_path_cache = None
    _iframe_path_cache_url = None
    # --- Iframe content cache ---
    _iframe_content_cache = None
    _iframe_content_cache_url = None

    async def get_cached_iframe_paths(self, page: Page):
        url = page.url
        if self._iframe_path_cache and self._iframe_path_cache_url == url:
            return self._iframe_path_cache

        persisted = self._persistent_cache.get("iframe_paths", {}).get(url)
        if persisted is not None:
            self._iframe_path_cache = persisted
            self._iframe_path_cache_url = url
            return persisted

        # Discover and cache iframe paths
        iframe_paths = await collect_iframe_elements(page)
        self._iframe_path_cache = iframe_paths
        self._iframe_path_cache_url = url
        self._persist_iframe_cache(url, iframe_paths=iframe_paths)
        return iframe_paths

    async def get_cached_iframe_content(self, page: Page):
        url = page.url
        if self._iframe_content_cache and self._iframe_content_cache_url == url:
            return self._iframe_content_cache

        persisted = self._persistent_cache.get("iframe_content", {}).get(url)
        if persisted is not None:
            self._iframe_content_cache = persisted
            self._iframe_content_cache_url = url
            return persisted

        # Analyze and cache iframe content summaries
        iframe_status = await check_and_refresh_iframe_content(page)
        self._iframe_content_cache = iframe_status
        self._iframe_content_cache_url = url
        self._persist_iframe_cache(url, iframe_status=iframe_status)
        return iframe_status

    def parse_step_to_action(self, step: str) -> dict:
        """Parse a test step into a structured action dict."""
        step_lower = step.lower().strip()
        # Wait
        m = re.match(r'wait\s*(\d+)?', step_lower)
        if m:
            seconds = int(m.group(1)) if m.group(1) else 1
            return {"action": "wait", "locator": "page", "value": seconds, "step": step}
        # Scroll
        if step_lower.startswith("scroll"):
            direction = "down" if "down" in step_lower else ("up" if "up" in step_lower else "down")
            return {"action": "scroll", "locator": "page", "value": direction, "step": step}
        # Navigation
        nav_match = re.match(r'navigate to (https?://\S+)', step_lower)
        if nav_match:
            url = nav_match.group(1)
            return {"action": "navigate", "locator": "url", "value": url, "step": step}
        # Click by quoted text
        quoted = re.search(r'"([^"]+)"', step)
        if quoted:
            return {"action": "click", "locator": "text", "value": quoted.group(1), "step": step}
        # Fallback: treat as complex (needs LLM)
        return {"action": "complex", "step": step}

    async def run_structured_test_steps(self, page: Page, steps: list) -> list:
        """Optimized: Parse steps once, execute with direct selectors, cache iframes, call LLM only if needed. LLM is NEVER called for wait, scroll, or navigate steps."""
        actions = [self.parse_step_to_action(s) for s in steps]
        results = []
        iframe_paths = await self.get_cached_iframe_paths(page)
        for action in actions:

            # Never call LLM for these actions
            if action["action"] in ("wait", "scroll", "navigate"):
                if action["action"] == "wait":
                    await page.wait_for_timeout(action["value"] * 1000)
                    results.append({"success": True, "action": action, "details": {"wait": action["value"]}})
                elif action["action"] == "scroll":
                    direction = action["value"]
                    await page.evaluate(f"window.scrollBy(0, {{'down': 500, 'up': -500}}.get('{direction}', 500))")
                    results.append({"success": True, "action": action, "details": {"scroll": direction}})
                elif action["action"] == "navigate":
                    await page.goto(action["value"])
                    results.append({"success": True, "action": action, "details": {"navigate": action["value"]}})
                continue
            if action["action"] == "click":
                # Try direct Playwright selectors
                try:
                    el = await page.query_selector(f'text="{action["value"]}"')
                    if el:
                        await el.click(timeout=1000)
                        results.append({"success": True, "action": action, "details": {"clicked": action["value"]}})
                        continue
                except Exception as e:
                    results.append({"success": False, "action": action, "error": str(e)})
                    continue
            # Complex: call LLM with minimal context (not full HTML)
            if action["action"] == "complex":
                # Only send minimal visible elements
                elements = await page.query_selector_all('[role], [aria-label], [data-testid]')
                summary = []
                for el in elements[:10]:
                    try:
                        tag = await el.evaluate('el => el.tagName.toLowerCase()')
                        aria = await el.get_attribute('aria-label')
                        role = await el.get_attribute('role')
                        text = await el.text_content()
                        testid = await el.get_attribute('data-testid')
                        summary.append({"tag": tag, "role": role, "aria-label": aria, "data-testid": testid, "text": text})
                    except Exception:
                        continue
                # Only send this summary (not full HTML) to the LLM
                # llm_result = await self.call_llm(action["step"], summary)
                # For now, just log and skip
                results.append({"success": False, "action": action, "llm_context": summary, "error": "LLM call required (not implemented in this patch)"})
        return results

    def __init__(self, email: str, password: str, openai_client=None):
        self.email = email
        self.password = password
        self.logged_in = False
        self.client = openai.AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY",""),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT",""),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION","")
        )
        self.action_history = []
        self.current_context = {}

        self.cache_dir = Path(__file__).resolve().parent.parent / ".cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._persistent_cache_file = self.cache_dir / "web_agent_cache.json"
        self._persistent_cache = self._load_persistent_cache()
        self._page_context_cache: Dict[str, Any] = {}

        # --- Action caching ---
        # Context-aware cache: keyed by SHA256(step + url + title + active_element + recent_action_count)
        self._action_cache: Dict[str, Dict[str, Any]] = {}
        # Secondary cache for cross-test-case reuse: keyed by normalised step text
        self._step_cache: Dict[str, Dict[str, Any]] = {}
        # Load existing caches from disk if present
        self._load_action_caches()

        # --- Cache metrics ---
        self.llm_request_count: int = 0
        self.cache_hit_count: int = 0
        self.context_cache_hit_count: int = 0
        self.cross_test_cache_hit_count: int = 0

        # --- Prompt token metrics ---
        self.prompt_length_before_trim: int = 0
        self.prompt_length_after_trim: int = 0
        self.total_prompt_trim_tokens_saved: int = 0
        self.total_cache_hit_tokens_saved: int = 0

        # --- Cost savings (GPT-4o-mini pricing) ---
        self.total_cost_saved: float = 0.0
        self.input_token_cost_per_1k: float = 0.00015
        self.output_token_cost_per_1k: float = 0.0006

    def reset_iframe_caches_for_test(self) -> None:
        """Reset iframe caches between test cases to avoid stale DOM data.
        
        This clears the in-memory caches that were populated during previous tests:
        - _iframe_path_cache: Cached iframe structure/paths
        - _iframe_path_cache_url: URL of cached structure
        - _iframe_content_cache: Cached iframe content analysis
        - _iframe_content_cache_url: URL of cached content
        - _page_context_cache: Page-specific context data
        
        Called before EACH test case to ensure fresh iframe discovery.
        """
        print("[TEST ISOLATION] Resetting iframe caches...")
        AIAdhocWebAgent._iframe_path_cache = None
        AIAdhocWebAgent._iframe_path_cache_url = None
        AIAdhocWebAgent._iframe_content_cache = None
        AIAdhocWebAgent._iframe_content_cache_url = None
        self._page_context_cache.clear()
        print("[TEST ISOLATION] Iframe caches reset - next test will re-discover page structure")

    def _load_persistent_cache(self) -> Dict[str, Any]:
        """Load persistent cache from disk to reuse iframe analysis across runs."""
        try:
            if self._persistent_cache_file.exists():
                with self._persistent_cache_file.open("r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            pass
        return {"iframe_paths": {}, "iframe_content": {}}

    def _save_persistent_cache(self) -> None:
        """Persist cache to disk for reuse across test runs."""
        try:
            with self._persistent_cache_file.open("w", encoding="utf-8") as f:
                json.dump(self._persistent_cache, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _persist_iframe_cache(self, url: str, iframe_paths: Optional[List[Dict[str, Any]]] = None, iframe_status: Optional[Dict[str, Any]] = None) -> None:
        """Save iframe cache data for a page URL."""
        try:
            if iframe_paths is not None:
                self._persistent_cache.setdefault("iframe_paths", {})[url] = iframe_paths
            if iframe_status is not None:
                self._persistent_cache.setdefault("iframe_content", {})[url] = iframe_status
            self._save_persistent_cache()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Action caching helpers
    # ------------------------------------------------------------------

    def _load_action_caches(self) -> None:
        """Load action_cache.json and step_cache.json from the cache/ directory."""
        cache_root = Path(__file__).resolve().parent.parent / "cache"
        try:
            action_file = cache_root / "action_cache.json"
            if action_file.exists():
                with action_file.open("r", encoding="utf-8") as f:
                    self._action_cache = json.load(f)
                print(f"[CACHE] Loaded {len(self._action_cache)} action cache entries from disk")
        except Exception as e:
            print(f"[CACHE] Could not load action cache (starting fresh): {e}")
            self._action_cache = {}

        try:
            step_file = cache_root / "step_cache.json"
            if step_file.exists():
                with step_file.open("r", encoding="utf-8") as f:
                    self._step_cache = json.load(f)
                print(f"[CACHE] Loaded {len(self._step_cache)} step cache entries from disk")
        except Exception as e:
            print(f"[CACHE] Could not load step cache (starting fresh): {e}")
            self._step_cache = {}

    def _normalize_step(self, step: str) -> str:
        """Normalise a step string for cache key generation.

        Lowercases, strips whitespace, and removes common UI noise words so
        that semantically identical steps share the same cache key.
        """
        if not step:
            return ""
        normalised = step.lower().strip()
        ui_noise = [
            r"\bbutton\b", r"\btab\b", r"\bmenu\b", r"\bdialog\b",
            r"\bdropdown\b", r"\bcard\b", r"\bsection\b", r"\bpanel\b",
            r"\blink\b", r"\bitem\b", r"\boption\b", r"\bfield\b",
            r"\bcontrol\b", r"\bwidget\b", r"\bicon\b", r"\bthe\b",
            r"\ba\b", r"\ban\b",
        ]
        for pattern in ui_noise:
            normalised = re.sub(pattern, "", normalised)
        # Collapse multiple spaces
        normalised = re.sub(r"\s+", " ", normalised).strip()
        return normalised

    def _build_action_cache_key(self, step: str, page_context: Dict[str, Any]) -> str:
        """Build a stable SHA-256 cache key from step + lightweight page context."""
        normalised = self._normalize_step(step)

        # URL without query params
        raw_url = str(page_context.get("url") or "")
        url_base = raw_url.split("?")[0]

        title = str(page_context.get("title") or "")

        active_element = page_context.get("active_element") or {}
        active_tag = str(active_element.get("tag") or "")

        recent_actions = page_context.get("recent_actions") or []
        recent_count = str(len(recent_actions))

        raw = f"{normalised}|{url_base}|{title}|{active_tag}|{recent_count}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def save_cache(self) -> None:
        """Persist action and step caches to the cache/ directory and log savings."""
        cache_root = Path(__file__).resolve().parent.parent / "cache"
        try:
            cache_root.mkdir(parents=True, exist_ok=True)

            action_file = cache_root / "action_cache.json"
            with action_file.open("w", encoding="utf-8") as f:
                json.dump(self._action_cache, f, ensure_ascii=False, indent=2)

            step_file = cache_root / "step_cache.json"
            with step_file.open("w", encoding="utf-8") as f:
                json.dump(self._step_cache, f, ensure_ascii=False, indent=2)

            total_requests = self.llm_request_count + self.cache_hit_count
            hit_rate = (
                (self.cache_hit_count / total_requests * 100) if total_requests > 0 else 0.0
            )
            estimated_cost_saved = (
                (self.total_cache_hit_tokens_saved / 1000) * self.input_token_cost_per_1k
                + (self.total_cache_hit_tokens_saved / 1000) * self.output_token_cost_per_1k
            )
            self.total_cost_saved += estimated_cost_saved

            print("\n" + "=" * 60)
            print("CACHE SAVE REPORT")
            print("=" * 60)
            print(f"  Action cache entries : {len(self._action_cache)}")
            print(f"  Step cache entries   : {len(self._step_cache)}")
            print(f"  LLM requests made    : {self.llm_request_count}")
            print(f"  Cache hits (avoided) : {self.cache_hit_count}")
            print(f"    Context hits       : {self.context_cache_hit_count}")
            print(f"    Cross-test hits    : {self.cross_test_cache_hit_count}")
            print(f"  Cache hit rate       : {hit_rate:.1f}%")
            print(f"  Prompt tokens saved  : {self.total_prompt_trim_tokens_saved:,}")
            print(f"  Cache tokens saved   : {self.total_cache_hit_tokens_saved:,}")
            print(f"  Est. API cost saved  : ${self.total_cost_saved:.6f}")
            print(f"  Pricing (input/output): ${self.input_token_cost_per_1k}/1k  /  ${self.output_token_cost_per_1k}/1k")
            print(f"  Cache saved to       : {cache_root.absolute()}")
            print("=" * 60 + "\n")

        except Exception as e:
            print(f"[CACHE] Failed to save cache: {e}")


    def _is_rate_limit_error(self, error: Exception) -> bool:
        """Check if an exception is a rate limit error."""
        error_str = str(error).lower()
        error_type = type(error).__name__
        
        # Check for RateLimitError exception type
        if "RateLimitError" in error_type or "rate_limit" in error_str:
            return True
        
        # Check for 429 status code in error message
        if "429" in error_str:
            return True
        
        # Check for APIError with status_code 429
        if hasattr(error, 'status_code') and error.status_code == 429:
            return True
        
        # Check for common rate limit error messages
        rate_limit_indicators = [
            "rate limit",
            "too many requests",
            "throttled",
            "quota exceeded",
            "requests per minute",
            "requests per day",
            "ratelimitreached"
        ]
        return any(indicator in error_str for indicator in rate_limit_indicators)
    
    def _extract_wait_time_from_error(self, error: Exception) -> Optional[int]:
        """Extract suggested wait time from rate limit error message.
        Returns the wait time in seconds, or None if not found."""
        error_str = str(error)
        
        # Look for patterns like "retry after 60 seconds" or "wait 60 seconds"
        patterns = [
            r"retry after (\d+)\s*seconds?",
            r"wait (\d+)\s*seconds?",
            r"(\d+)\s*seconds?.*retry",
            r"(\d+)\s*seconds?.*wait"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, error_str, re.IGNORECASE)
            if match:
                wait_time = int(match.group(1))
                # Add a small buffer (10%) to be safe
                return int(wait_time * 1.1)
        
        return None

    async def _type_in_teams_textbox(self, element, input_text: str, frame, scope=None) -> bool:
        """Special method for typing in Teams textboxes which often have unique behavior."""
        try:
            # Teams textboxes often need focus first
            await element.focus()
            await element.wait_for_element_state("stable", timeout=1000)
            
            # Try multiple typing strategies for Teams
            typing_methods = [
                # Method 1: Direct fill
                lambda: element.fill(input_text),
                # Method 2: Clear and type
                lambda: element.fill("") and element.type(input_text),
                # Method 3: Keyboard typing
                lambda: element.type(input_text),
                # Method 4: JavaScript value setting
                lambda: element.evaluate(f"(el) => {{ el.textContent = '{input_text}'; el.dispatchEvent(new Event('input', {{ bubbles: true }})); }}"),
                # Method 5: Contenteditable handling
                lambda: element.evaluate(f"(el) => {{ el.innerHTML = '{input_text}'; el.dispatchEvent(new Event('input', {{ bubbles: true }})); }}")
            ]
            
            for i, method in enumerate(typing_methods):
                try:
                    await method()
                    print(f"[DEBUG] Teams textbox typing method {i+1} successful")
                    return True
                except Exception as e:
                    print(f"[DEBUG] Teams textbox typing method {i+1} failed: {e}")
                    continue
            
            return False
            
        except Exception as e:
            print(f"[DEBUG] Teams textbox typing failed: {e}")
            return False

    async def _wait_for_element_interaction_ready(self, element, frame, scope=None, timeout_seconds: int = 10) -> bool:
        """Wait for an element to be truly ready for interaction."""
        try:
            # Wait for element to be stable
            if not await self._wait_for_element_stable(element, timeout_seconds):
                return False
            
            # Verify frame is still attached
            try:
                if scope is not None:
                    await scope.evaluate("() => document.body.offsetHeight")
                else:
                    await frame.evaluate("() => document.body.offsetHeight")
            except Exception:
                print(f"[DEBUG] Frame is no longer attached during interaction readiness check")
                return False
            
            # Verify element is still attached and clickable
            if not await self._is_element_clickable(element):
                return False
            
            return True
            
        except Exception as e:
            print(f"[DEBUG] Element interaction readiness check failed: {e}")
            return False

    async def _wait_for_page_ready(self, page: Page, timeout_seconds: int = 10) -> bool:
        """Wait for the page to be in a ready state before executing actions."""
        try:
            # Wait for network to be idle
            await page.wait_for_load_state("networkidle", timeout=timeout_seconds * 1000)
            
            # Wait for DOM to be stable
            await page.wait_for_function("""
                () => {
                    return document.readyState === 'complete' && 
                           !document.querySelector('[aria-busy="true"]') &&
                           !document.querySelector('[data-loading="true"]');
                }
            """, timeout=timeout_seconds * 1000)
            
            return True
        except Exception as e:
            # Fallback: just wait a bit
            try:
                await page.wait_for_timeout(500)
                return True
            except Exception:
                return False

    async def _wait_for_element_stable(self, element, timeout_seconds: int = 2) -> bool:
        """Wait for an element to be in a stable state before interaction."""
        try:
            await element.wait_for_element_state("stable", timeout=timeout_seconds * 1000)
            return True
        except Exception:
            try:
                # Fallback: wait for element to be visible and enabled
                await element.wait_for_element_state("visible", timeout=2000)
                await element.wait_for_element_state("enabled", timeout=2000)
                return True
            except Exception:
                return False

    async def _is_element_clickable(self, element) -> bool:
        """Check if an element is clickable by verifying its state and properties."""
        try:
            # Check if element is visible and has dimensions
            bbox = await element.bounding_box()
            if not bbox or bbox["width"] <= 0 or bbox["height"] <= 0:
                return False
            
            # Check if element is not disabled
            disabled = await element.get_attribute("disabled")
            if disabled is not None:
                return False
            
            # Check if element is not hidden
            hidden = await element.get_attribute("hidden")
            if hidden is not None:
                return False
            
            # Check computed styles for visibility
            try:
                is_visible = await element.evaluate("""
                    (el) => {
                        const style = window.getComputedStyle(el);
                        return style.display !== 'none' && 
                               style.visibility !== 'hidden' && 
                               style.opacity !== '0' &&
                               el.offsetWidth > 0 && 
                               el.offsetHeight > 0;
                    }
                """)
                return is_visible
            except Exception:
                # If we can't check computed styles, assume it's clickable
                return True
                
        except Exception:
            return False

    async def _robust_click(self, element_or_locator, page: Optional[Page] = None, frame: Optional[Page] = None, timeout: int = 30000) -> bool:
        """Attempt to click an element with multiple fallbacks:
        - Scroll into view
        - Locator.click / ElementHandle.click
        - JavaScript click
        - force click
        - Coordinate click via page.mouse
        Returns True if any method succeeds, False otherwise.
        """
        try:
            handle = None

            # If a Locator is passed, try to use it directly first
            if hasattr(element_or_locator, "element_handle"):
                try:
                    handle = await element_or_locator.element_handle()
                except Exception:
                    handle = None

            # If it's already an element handle, use it
            if not handle and hasattr(element_or_locator, "bounding_box"):
                handle = element_or_locator

            # If locator has a 'first' property, try to resolve the first element
            if not handle and hasattr(element_or_locator, "first"):
                try:
                    handle = await element_or_locator.first.element_handle()
                except Exception:
                    handle = None

            if not handle:
                print("[DEBUG] _robust_click: could not resolve element handle")
                return False

            # Bring into view when possible
            try:
                await handle.scroll_into_view_if_needed()
            except Exception:
                pass

            # If original argument supports click (Locator), try it first
            if hasattr(element_or_locator, "click") and hasattr(element_or_locator, "element_handle"):
                try:
                    await element_or_locator.click(timeout=timeout)
                    return True
                except Exception:
                    pass

            # Try element handle click
            try:
                await handle.click(timeout=timeout)
                return True
            except Exception:
                pass

            # Try JavaScript click as a fallback
            try:
                await handle.evaluate("(node) => { try { node.click(); } catch(e) { node.dispatchEvent(new MouseEvent('click', {bubbles:true,cancelable:true})); } }")
                return True
            except Exception:
                pass

            # Try force click via locator if possible
            try:
                if hasattr(element_or_locator, "click"):
                    await element_or_locator.click(force=True, timeout=timeout)
                    return True
            except Exception:
                pass

            # Try force click on element handle if supported
            try:
                await handle.click(force=True, timeout=timeout)
                return True
            except Exception:
                pass

            # Coordinate click via bounding box
            try:
                bb = await handle.bounding_box()
                if bb:
                    target_page = frame or page
                    if target_page:
                        await target_page.mouse.click(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
                        return True
            except Exception:
                pass

            return False
        except Exception as e:
            print(f"[DEBUG] _robust_click error: {e}")
            return False

    def _collect_all_frames(self, page: Page):
        """
        Return a flat list of the main frame and all descendant frames (depth-first order).
        """
        frames = []

        def visit(frame):
            frames.append(frame)
            for child in frame.child_frames:
                visit(child)

        visit(page.main_frame)
        return frames

    def _get_descendant_frames_deep_first(self, start_frame: Page) -> List[Page]:
        """Return a list of frames starting from deepest descendants up to the start_frame.
        This ensures we try the most specific (deepest) iframe first when a frame_path is provided.
        """
        result: List[Page] = []

        def visit(f):
            for child in getattr(f, 'child_frames', []):
                visit(child)
            result.append(f)

        visit(start_frame)
        return result

    async def _collect_iframe_elements(self, page: Page, frame_path: str = "main", max_depth: int = 5, current_depth: int = 0) -> List[Dict[str, Any]]:
        """
        Thin wrapper around iframe utilities.
        Kept for backward compatibility; core logic lives in utils.helpers.iframes_utils.
        """
        return await collect_iframe_elements(page, frame_path=frame_path, max_depth=max_depth, current_depth=current_depth)

    async def _analyze_iframe_content(self, iframe_frame: Page) -> Dict[str, Any]:
        """
        Thin wrapper around iframe utilities.
        Kept for backward compatibility; core logic lives in utils.helpers.iframes_utils.
        """
        return await analyze_iframe_content(iframe_frame)

    async def _extract_element_info(self, element) -> Dict[str, Any]:
        """
        Thin wrapper around iframe utilities.
        Kept for backward compatibility; core logic lives in utils.helpers.iframes_utils.
        """
        return await extract_element_info(element)

    async def _handle_iframe_click_with_llm_guidance(self, iframe_frame, iframe_id: str, action: Dict[str, Any], result: Dict[str, Any]) -> bool:
        """
        Use LLM to determine the correct element within the iframe based on detailed context.
        Supports both click and type actions.
        LLM is NEVER called for wait, scroll, or navigate steps.
        """
        # Short-circuit: never call LLM for wait, scroll, or navigate
        if action.get("action") in ("wait", "scroll", "navigate"):
            result["success"] = True
            result["details"] = {"skipped_llm": True, "action": action["action"]}
            return True
        # ...existing code...
        try:
            step_description = action.get("description", "")
            print(f"[DEBUG] Using LLM to find element in iframe for step: {step_description}")
            action_type = action.get("action", "click")
            input_text = action.get("input_text", "")
            # ...existing code...
            result["details"]["llm_selection"] = selection
            return True
            # Success, exit retry loop (removed unreachable break)
        except Exception as e:
            print(f"[DEBUG] Error in LLM-guided iframe click: {e}")
            return False

    def _extract_quoted(self, text: str) -> str:
        import re
        if not text:
            return ""
        m = re.search(r"['\"]([^'\"]+)['\"]", text)
        return m.group(1).strip() if m else ""

    async def _find_element_by_locators_across_frames(self, page: Page, locator_value_pairs: List[tuple]) -> Optional[Dict[str, Any]]:
        """Try multiple locator strategies across all accessible frames and return the first hit."""
        for locator, value in locator_value_pairs:
            if not value:
                continue
            found = await self._find_element_in_frames(page, locator, value)
            if found:
                found["locator"] = locator
                found["value"] = value
                return found
        return None

    async def _try_direct_click_action(self, page: Page, step: str) -> Optional[Dict[str, Any]]:
        """Try a direct click locator before invoking LLM."""
        step_lower = step.lower()
        if not any(keyword in step_lower for keyword in ["click", "select", "open", "choose", "press", "tap", "activate"]):
            return None

        target = self._extract_quoted(step)
        if not target:
            target = re.sub(r'^(click|select|open|choose|press|tap|activate)\b', '', step, flags=re.IGNORECASE).strip()
            target = re.sub(r'\b(button|link|tab|menu|item|option|panel|dialog|card|row|row-card)\b$', '', target, flags=re.IGNORECASE).strip()
            target = re.sub(r'^(the|a|an)\s+', '', target, flags=re.IGNORECASE).strip()

        if not target:
            return None

        locator_candidates = [
            ("data-testid", target),
            ("aria-label", target),
            ("placeholder", target),
            ("id", target),
            ("text", target),
        ]

        found = await self._find_element_by_locators_across_frames(page, locator_candidates)
        if not found:
            return None

        return {
            "action": "click",
            "locator": found["locator"],
            "value": found["value"],
            "frame_path": found.get("frame_path"),
            "description": f"Direct locator click for '{target}'",
            "confidence": 0.95,
            "reasoning": "Found a matching element across frames using deterministic locators, skipping LLM.",
        }

    async def _scroll_to_text_in_frame(self, frame: Page, target: str) -> bool:
        """
        Robustly scroll until a node containing `target` is actually in the viewport.

        Why: many UIs use nested scroll containers / virtualized lists where a single
        scrollIntoView call on the first match is insufficient or targets the wrong node.
        """
        import json
        import re

        def _selector_for_text(txt: str) -> str:
            # :text-matches() takes a regex string; escape user text to treat it literally.
            pattern = re.escape(txt.strip())
            # Use JSON quoting to safely embed arbitrary text (quotes, backslashes, etc.)
            return f":text-matches({json.dumps(pattern)}, 'i')"

        async def _is_in_viewport(el) -> bool:
            try:
                return await el.evaluate(
                    """(node) => {
                      if (!node) return false;
                      const r = node.getBoundingClientRect();
                      const vh = (window.visualViewport && window.visualViewport.height) || window.innerHeight;
                      const vw = (window.visualViewport && window.visualViewport.width) || window.innerWidth;
                      if (!r || r.width <= 0 || r.height <= 0) return false;
                      const cx = r.left + r.width / 2;
                      const cy = r.top + r.height / 2;
                      return cx >= 0 && cx <= vw && cy >= 0 && cy <= vh;
                    }"""
                )
            except Exception:
                return False

        try:
            target = (target or "").strip()
            if not target:
                return False

            # Prefer text lookup that matches rendered text nodes broadly.
            candidates = [
                frame.get_by_text(target, exact=False),
                frame.locator(_selector_for_text(target)),
                frame.locator(f"button:has-text({json.dumps(target)})"),
                frame.locator(f"[role='button']:has-text({json.dumps(target)})"),
                frame.locator(f"[role='link']:has-text({json.dumps(target)})"),
                frame.locator(f"span:has-text({json.dumps(target)})"),
            ]

            async def _try_scroll_candidates() -> bool:
                for loc in candidates:
                    try:
                        count = await loc.count()
                    except Exception:
                        count = 0
                    if count <= 0:
                        continue

                    # Try the first few matches; some pages have repeated labels.
                    for i in range(min(count, 5)):
                        try:
                            el = loc.nth(i)
                            await el.scroll_into_view_if_needed(timeout=3000)
                            # Center it to avoid sticky headers covering it.
                            try:
                                await el.evaluate(
                                    "(node) => node.scrollIntoView({block: 'center', inline: 'nearest', behavior: 'instant'})"
                                )
                            except Exception:
                                pass
                            await frame.wait_for_timeout(100)
                            if await _is_in_viewport(el):
                                return True
                        except Exception:
                            continue
                return False

            # 1) Try without manual scrolling first.
            if await _try_scroll_candidates():
                print(f"[SUCCESS] Scrolled to text: {target}")
                return True

            # 2) If not found/visible, progressively scroll (helps virtualized lists).
            page_obj = getattr(frame, "page", None) or frame
            for _ in range(18):
                try:
                    # Wheel scroll on the owning page; frames themselves don't have mouse.
                    if hasattr(page_obj, "mouse"):
                        await page_obj.mouse.wheel(0, 900)
                    else:
                        await frame.evaluate("() => window.scrollBy(0, 900)")
                except Exception:
                    try:
                        await frame.evaluate("() => window.scrollBy(0, 900)")
                    except Exception:
                        pass
                await frame.wait_for_timeout(100)
                if await _try_scroll_candidates():
                    print(f"[SUCCESS] Scrolled to text: {target}")
                    return True

            print(f"[DEBUG] Scroll to text failed (not found/visible after scrolling): {target}")
            return False
        except Exception as e:
            print(f"[DEBUG] Scroll to text failed: {e}")
            return False

    async def _click_share_for_agent_in_frame(self, frame: Page, agent_name: str) -> bool:
        """
        Click the Share button that belongs to the row/card containing `agent_name`.
        Strategy: Find the agent name FIRST to establish the exact container, then locate Share within it.
        """
        import json
        import re

        try:
            agent_name = (agent_name or "").strip()
            if not agent_name:
                return False

            # First: Find the agent name element and its container boundary
            # Then: Search for Share button ONLY within that container
            handle = await frame.evaluate_handle(
                """(targetName) => {
                  if (!targetName) return null;
                  const norm = (s) => (s || "").toLowerCase().trim();
                  const target = norm(targetName);

                  // Step 1: Find all text nodes containing the exact agent name
                  const walker = document.createTreeWalker(
                    document.body,
                    NodeFilter.SHOW_TEXT,
                    null,
                    false
                  );

                  let textNode;
                  const matches = [];
                  while (textNode = walker.nextNode()) {
                    if (norm(textNode.textContent).includes(target)) {
                      matches.push(textNode);
                    }
                  }

                  if (matches.length === 0) return null;

                  // Step 2: For each text node match, find its closest container (row/card/listitem)
                  const rowSelectors = [
                    '[role="row"]',
                    '[role="listitem"]',
                    'tr',
                    'li',
                    '[data-testid*="row"]',
                    '[data-automation-id*="row"]',
                    '[data-automationid*="row"]',
                    '[data-item-index]',
                    '[data-row-index]',
                    '.list-item',
                    '.agent-item',
                    '.card'
                  ];

                  for (const textNode of matches) {
                    let container = textNode.parentElement;

                    // Find the minimal container that has both the agent name and is a proper row/card
                    let bestContainer = null;
                    for (let depth = 0; depth < 10 && container; depth++) {
                      const containerText = norm(container.innerText || container.textContent || "");

                      // Check if this container has the agent name
                      if (containerText.includes(target)) {
                        // Check if it's a recognized row/container element
                        const isRowElement = rowSelectors.some(sel => container.matches(sel));
                        if (isRowElement || depth <= 3) {
                          bestContainer = container;
                          break;
                        }
                      }
                      container = container.parentElement;
                    }

                    if (!bestContainer) continue;

                    // Step 3: Find Share button ONLY within this container
                    const shareBtn = bestContainer.querySelector(
                      "button[aria-label='Share'], button[title='Share'], button[aria-label*='Share'], button[title*='Share'], [role='button'][aria-label*='Share']"
                    );

                    if (shareBtn) {
                      return shareBtn;
                    }
                  }

                  return null;
                }""",
                agent_name,
            )

            share_btn = handle.as_element() if handle else None
            if not share_btn:
                print(f"[DEBUG] No Share button found for agent: {agent_name}")
                return False

            try:
                await share_btn.scroll_into_view_if_needed()
            except Exception:
                pass

            page_obj = getattr(frame, "page", None) or frame
            try:
                await share_btn.click(timeout=4000)
            except Exception:
                # Coordinate click fallback
                try:
                    bb = await share_btn.bounding_box()
                    if bb and hasattr(page_obj, "mouse"):
                        await page_obj.mouse.click(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
                    else:
                        raise
                except Exception as e2:
                    print(f"[DEBUG] Coordinate Share click failed: {e2}")
                    return False

            print(f"[SUCCESS] Clicked Share for agent: {agent_name}")
            return True
        except Exception as e:
            print(f"[DEBUG] Scoped Share click failed: {e}")
            return False

    async def _click_more_for_agent_in_frame(self, page_or_frame, agent_name: str) -> bool:
        """
        Click the More (...) button for the row containing `agent_name` in the main
        agent-builder list area — NOT the left navigation panel.

        Strategy:
        1. Resolve the main content container (agentBuilderList div or equivalent)
           so the left-side nav panel agents are excluded entirely.
        2. Within that container, find the row/card whose text matches agent_name.
        3. Click the More button ONLY inside that row.
        4. Falls back to all frames if the main container is not found.
        """
        agent_name = (agent_name or "").strip()
        if not agent_name:
            return False

        # Build an ordered list of frames to search: deepest iframes first, main last
        frames_to_search = []
        try:
            if hasattr(page_or_frame, "main_frame"):
                page = page_or_frame
                frames_to_search = list(reversed(self._collect_all_frames(page)))
                frames_to_search.append(page.main_frame)
            else:
                frames_to_search = [page_or_frame]
        except Exception:
            frames_to_search = [page_or_frame]

        for frame in frames_to_search:
            try:
                handle = await frame.evaluate_handle(
                    """(targetName) => {
                      if (!targetName) return null;
                      const norm = (s) => (s || "").toLowerCase().trim();
                      const target = norm(targetName);

                      // ── Step 1: Resolve the main agent-builder list container ──────────────
                      // Try known IDs / selectors for the main content area first.
                      // This EXCLUDES the left navigation rail so we never click its More button.
                      const mainContainerSelectors = [
                        '#agentBuilderList',
                        '[id*="agentBuilderList"]',
                        '[data-testid*="agentBuilderList"]',
                        '[data-automation-id*="agentBuilderList"]',
                        // Generic "main content" region selectors (Teams / M365 patterns)
                        'main[role="main"]',
                        '[role="main"]',
                        '[data-testid*="agent-list"]',
                        '[data-testid*="agentList"]',
                        '[class*="agentBuilderList"]',
                        '[class*="agent-list"]',
                        '[class*="agentList"]',
                        // Fallback: a scrollable content panel that is NOT a nav/sidebar
                        '.fui-DataGrid',
                        '[role="grid"]',
                        '[role="list"]:not(nav *)',
                        '[role="table"]'
                      ];

                      let searchRoot = null;
                      for (const sel of mainContainerSelectors) {
                        try {
                          const el = document.querySelector(sel);
                          if (el) {
                            // Make sure this element is NOT inside a navigation panel
                            const isInNav = el.closest('nav, [role="navigation"], [aria-label*="navigation" i], [aria-label*="sidebar" i], [class*="sidebar"], [class*="nav-panel"], [id*="sidebar"]');
                            if (!isInNav) {
                              searchRoot = el;
                              break;
                            }
                          }
                        } catch(e) {}
                      }

                      // If no dedicated container found, fall back to document.body but
                      // explicitly skip all navigation / sidebar sections.
                      if (!searchRoot) {
                        searchRoot = document.body;
                      }

                      // ── Step 2: Find text nodes containing the agent name ────────────────
                      // Walk only within searchRoot, skipping nav/sidebar subtrees.
                      const navExcludeSelectors = [
                        'nav',
                        '[role="navigation"]',
                        '[aria-label*="navigation" i]',
                        '[aria-label*="sidebar" i]',
                        '[class*="sidebar"]',
                        '[class*="nav-panel"]',
                        '[id*="sidebar"]',
                        '[data-tid*="left-rail"]',
                        '[data-testid*="left-rail"]',
                        '[class*="leftRail"]',
                        '[class*="left-rail"]'
                      ];

                      function isInsideNav(node) {
                        let el = node.nodeType === Node.TEXT_NODE ? node.parentElement : node;
                        while (el) {
                          for (const sel of navExcludeSelectors) {
                            try { if (el.matches(sel)) return true; } catch(e) {}
                          }
                          el = el.parentElement;
                        }
                        return false;
                      }

                      const walker = document.createTreeWalker(
                        searchRoot,
                        NodeFilter.SHOW_TEXT,
                        { acceptNode: (node) => isInsideNav(node) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT },
                        false
                      );

                      const matches = [];
                      let textNode;
                      while (textNode = walker.nextNode()) {
                        if (norm(textNode.textContent).includes(target)) {
                          matches.push(textNode);
                        }
                      }
                      if (matches.length === 0) return null;

                      // ── Step 3: Walk up to the closest row/card container ────────────────
                      const rowSelectors = [
                        '[role="row"]', '[role="listitem"]', 'tr', 'li',
                        '[data-testid*="row"]', '[data-automation-id*="row"]',
                        '[data-automationid*="row"]', '[data-item-index]',
                        '[data-row-index]', '.list-item', '.agent-item', '.card'
                      ];

                      for (const textNode of matches) {
                        let container = textNode.parentElement;
                        let bestContainer = null;
                        for (let depth = 0; depth < 12 && container; depth++) {
                          const containerText = norm(container.innerText || container.textContent || "");
                          if (containerText.includes(target)) {
                            const isRow = rowSelectors.some(sel => { try { return container.matches(sel); } catch(e) { return false; } });
                            if (isRow || depth <= 4) {
                              bestContainer = container;
                              if (isRow) break;
                            }
                          }
                          container = container.parentElement;
                        }
                        if (!bestContainer) continue;

                        // ── Step 4: Find the More / ellipsis button ONLY in this container ──
                        const moreSelectors = [
                          "button[aria-label='More']",
                          "button[title='More']",
                          "button[aria-label*='More']",
                          "button[title*='More']",
                          "[role='button'][aria-label*='More']",
                          "[role='button'][title*='More']",
                          "button[aria-label*='...']",
                          "button[aria-label*='options' i]",
                          "button[aria-label*='actions' i]",
                          "button[aria-label*='menu' i]",
                          "[data-testid*='more']",
                          "[data-automation-id*='more']"
                        ];

                        for (const sel of moreSelectors) {
                          const btn = bestContainer.querySelector(sel);
                          if (btn) return btn;
                        }

                        // Last resort: any button whose visible label is "more" / "..." / ellipsis
                        const allBtns = bestContainer.querySelectorAll("button, [role='button']");
                        for (const btn of allBtns) {
                          const label = norm(btn.getAttribute('aria-label') || btn.title || btn.textContent || "");
                          if (label === 'more' || label === '...' || label === '\u22ef' || label === '\u2026') {
                            return btn;
                          }
                        }
                      }
                      return null;
                    }""",
                    agent_name,
                )

                more_btn = handle.as_element() if handle else None
                if not more_btn:
                    continue  # Try next frame

                # Scroll into view
                try:
                    await more_btn.scroll_into_view_if_needed()
                except Exception:
                    pass

                # Hover the row first — Teams/M365 often shows the More button only on hover
                try:
                    bb_hover = await more_btn.bounding_box()
                    if bb_hover:
                        page_obj_hover = getattr(frame, "page", None) or frame
                        if hasattr(page_obj_hover, "mouse"):
                            await page_obj_hover.mouse.move(
                                bb_hover["x"] + bb_hover["width"] / 2,
                                bb_hover["y"] + bb_hover["height"] / 2
                            )
                            await frame.wait_for_timeout(300)
                except Exception:
                    pass

                page_obj = getattr(frame, "page", None) or frame
                try:
                    await more_btn.click(timeout=4000)
                except Exception:
                    try:
                        bb = await more_btn.bounding_box()
                        if bb and hasattr(page_obj, "mouse"):
                            await page_obj.mouse.click(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
                        else:
                            raise
                    except Exception as e2:
                        print(f"[DEBUG] Coordinate More click failed in frame {getattr(frame, 'url', '?')}: {e2}")
                        continue

                print(f"[SUCCESS] Clicked More (...) for agent '{agent_name}' in frame: {getattr(frame, 'url', '?')}")
                return True

            except Exception as e:
                print(f"[DEBUG] Scoped More click failed in frame {getattr(frame, 'url', '?')}: {e}")
                continue

        print(f"[DEBUG] No More button found for agent '{agent_name}' in any frame")
        return False

    async def _ensure_toggle_state_in_frame(self, frame: Page, label: str, desired_on: bool) -> bool:
        """
        Ensure a toggle/checkbox/switch with matching label is in desired state.
        If requested ON and already ON, click OFF then ON (per requirement).
        """
        try:
            # Find by role switch/checkbox/button with text/aria-label
            candidates = [
                frame.get_by_role("switch", name=label, exact=False),
                frame.get_by_role("checkbox", name=label, exact=False),
                frame.locator(f"button:has-text('{label}')"),
                frame.locator(f"[aria-label*='{label}']"),
            ]
            toggle = None
            for c in candidates:
                try:
                    await c.first.wait_for(timeout=2000)
                    toggle = c.first
                    break
                except Exception:
                    continue
            if not toggle:
                return False

            async def _is_on(el) -> bool:
                try:
                    aria_checked = await el.get_attribute("aria-checked")
                    if aria_checked is not None:
                        return aria_checked.lower() in ["true", "mixed", "on", "1"]
                    aria_pressed = await el.get_attribute("aria-pressed")
                    if aria_pressed is not None:
                        return aria_pressed.lower() in ["true", "1", "on"]
                    cls = await el.get_attribute("class") or ""
                    return "on" in cls.lower() or "checked" in cls.lower() or "active" in cls.lower()
                except Exception:
                    return False

            current_on = await _is_on(toggle)
            # If need ON and already ON: toggle off then on
            if desired_on and current_on:
                try:
                    clicked = await self._robust_click(toggle, frame=frame)
                    await frame.wait_for_timeout(300)
                    if clicked:
                        clicked = await self._robust_click(toggle, frame=frame)
                    current_on = await _is_on(toggle)
                except Exception:
                    pass
            elif not desired_on and not current_on:
                # Need OFF but already OFF: click on then off
                try:
                    clicked = await self._robust_click(toggle, frame=frame)
                    await frame.wait_for_timeout(300)
                    if clicked:
                        clicked = await self._robust_click(toggle, frame=frame)
                    current_on = await _is_on(toggle)
                except Exception:
                    pass
            else:
                try:
                    clicked = await self._robust_click(toggle, frame=frame)
                    await frame.wait_for_timeout(300)
                    current_on = await _is_on(toggle)
                except Exception:
                    return False

            if desired_on == current_on:
                print(f"[SUCCESS] Toggle '{label}' set to {'ON' if desired_on else 'OFF'}")
                return True
            print(f"[DEBUG] Toggle '{label}' did not reach desired state")
            return False
        except Exception as e:
            print(f"[DEBUG] Toggle handling failed: {e}")
            return False

    async def _try_copilot_studio_targets(self, iframe_frame, action_type: str, desc: str, input_text: str, result: Dict[str, Any]) -> bool:
        """
        Deterministic fallback for Copilot Studio authoring fields (agent name, description, instructions).
        """
        desc_lower = desc.lower()

        # Heuristic buckets
        name_selectors = [
            "input[placeholder*='enter agent name' i]",
            "input[aria-label*='enter agent name' i]",
            "input[name='name']",
            "input[name='agentName']",
            "input[type='text']"
        ]
        description_selectors = [
            "textarea[placeholder*='describe what this agent should do' i]",
            "textarea[placeholder*='describe your agent' i]",
            "textarea[aria-label*='describe your agent' i]",
            "textarea[name*='description' i]",
            "[role='textbox'][aria-label*='describe' i]",
            "textarea"
        ]
        instruction_selectors = [
            "textarea[data-testid='instruction-input-field']",
            "textarea[placeholder*='instruction' i]",
            "textarea[aria-label*='instruction' i]",
            "textarea[name*='instruction' i]",
            "[role='textbox'][aria-label*='instruction' i]"
        ]

        targets = []
        if "enter agent name" in desc_lower or "agent name" in desc_lower:
            targets.extend(name_selectors)
        if "describe your agent" in desc_lower or "description input" in desc_lower:
            targets.extend(description_selectors)
        if "instruction input" in desc_lower or "instructions" in desc_lower:
            targets.extend(instruction_selectors)

        # If nothing matched keywords, bail
        if not targets:
            return False

        for selector in targets:
            try:
                elem = await iframe_frame.query_selector(selector)
                if not elem:
                    continue
                bbox = await elem.bounding_box()
                if not bbox or bbox["width"] <= 0 or bbox["height"] <= 0:
                    continue

                if action_type == "click":
                    clicked = await self._robust_click(elem, frame=iframe_frame)
                    if clicked:
                        result["success"] = True
                        result["details"]["action_performed"] = "click"
                        result["details"]["frame"] = "iframe:copilot-targeted"
                        result["details"]["selector_used"] = selector
                        print(f"[SUCCESS] Clicked copilot field via selector: {selector}")
                        return True
                    else:
                        print(f"[DEBUG] Copilot targeted selector click failed for selector: {selector}")
                        continue
                elif action_type == "type":
                    await elem.fill(input_text)
                    result["success"] = True
                    result["details"]["action_performed"] = "type"
                    result["details"]["input_text"] = input_text
                    result["details"]["frame"] = "iframe:copilot-targeted"
                    result["details"]["selector_used"] = selector
                    print(f"[SUCCESS] Typed into copilot field via selector: {selector}")
                    return True
            except Exception as e:
                print(f"[DEBUG] Copilot targeted selector failed ({selector}): {e}")
                continue

            return False

    async def _handle_iframe_click_action_with_analysis(self, iframe_frame, iframe_id: str, analysis: Dict[str, Any], result: Dict[str, Any]) -> bool:
        """
        Handle iframe click actions using comprehensive content analysis.
        """
        try:
            # Use the analyzed interactive elements for better targeting
            interactive_elements = analysis.get("interactive_elements", [])
            
            if not interactive_elements:
                print("[DEBUG] No interactive elements found in iframe analysis")
                return False
            
            # Prioritize elements based on common patterns
            priority_elements = []
            other_elements = []
            
            for elem_info in interactive_elements:
                if elem_info.get("visible", False):
                    # Prioritize elements with meaningful text or aria-labels
                    text = elem_info.get("text", "").strip()
                    aria_label = elem_info.get("aria_label", "").strip()
                    
                    if (text and len(text) > 0 and len(text) < 100) or \
                       (aria_label and len(aria_label) > 0 and len(aria_label) < 100):
                        priority_elements.append(elem_info)
                    else:
                        other_elements.append(elem_info)
            
            # Try priority elements first
            for elem_info in priority_elements:
                if await self._click_element_by_info(iframe_frame, elem_info, result):
                    return True
            
            # Try other elements
            for elem_info in other_elements:
                if await self._click_element_by_info(iframe_frame, elem_info, result):
                    return True
            
            return False
            
        except Exception as e:
            print(f"[DEBUG] Error in iframe click action with analysis: {e}")
            return False

    async def _get_all_accessible_frames_ordered(self, page: Page) -> List[Dict[str, Any]]:
        """
        Get all accessible iframe frames ordered by depth (deepest first).
        Returns list of dicts with 'frame' and 'path' keys.
        """
        from utils.helpers.iframes_utils import collect_iframe_elements
        
        accessible_frames = []
        
        # Always include main frame first (as fallback)
        accessible_frames.append({
            'frame': page.main_frame,
            'path': 'main',
            'depth': 0
        })
        
        try:
            # Collect all iframes
            iframes = await collect_iframe_elements(page, max_depth=5)
            
            # Sort by depth descending (deepest first)
            iframes_sorted = sorted(iframes, key=lambda x: x.get('depth', 0), reverse=True)
            
            for iframe_info in iframes_sorted:
                if iframe_info.get('content_accessible', False):
                    try:
                        # Try to get the frame using the path
                        frame = await get_iframe_frame_by_path(page, iframe_info['frame_path'])
                        if frame:
                            accessible_frames.append({
                                'frame': frame,
                                'path': iframe_info['frame_path'],
                                'depth': iframe_info.get('depth', 0)
                            })
                            print(f"[DEBUG] Added accessible frame: {iframe_info['frame_path']} (depth: {iframe_info.get('depth', 0)})")
                    except Exception as e:
                        print(f"[DEBUG] Could not access frame {iframe_info['frame_path']}: {e}")
                        continue
                        
        except Exception as e:
            print(f"[DEBUG] Error collecting accessible frames: {e}")
        
        print(f"[DEBUG] Found {len(accessible_frames)} accessible frames (including main)")
        return accessible_frames

    async def _find_element_in_frames(self, page: Page, locator: str, value: str) -> Optional[Dict[str, Any]]:
        """
        Find an element across all accessible frames, starting with deepest nested iframes.
        Also searches inside modal dialogs for iframes.
        Returns dict with 'element', 'frame_path', and 'frame' if found.
        """
        frames = await self._get_all_accessible_frames_ordered(page)

        for frame_info in frames:
            try:
                frame = frame_info['frame']
                frame_path = frame_info['path']

                print(f"[DEBUG] Searching in frame: {frame_path}")

                el = None
                if locator == "data-testid":
                    el = await frame.query_selector(f"[data-testid='{value}']")
                elif locator == "aria-label":
                    # Try exact match first
                    el = await frame.query_selector(f"[aria-label='{value}']")
                    if not el:
                        # Try contains match
                        candidates = await frame.query_selector_all(f"[aria-label*=\"{value}\"]")
                        if candidates:
                            # Prefer buttons
                            for cand in candidates:
                                try:
                                    tag = (await cand.evaluate("el => el.tagName.toLowerCase()")) or ""
                                    role = (await cand.get_attribute("role")) or ""
                                    if tag == "button" or role == "button":
                                        el = cand
                                        break
                                except Exception:
                                    continue
                            if not el and candidates:
                                el = candidates[0]
                elif locator == "placeholder":
                    try:
                        el = await frame.get_by_placeholder(value).element_handle()
                    except Exception:
                        el = None
                    if not el:
                        try:
                            el = await frame.get_by_label(value, exact=False).element_handle()
                        except Exception:
                            el = None
                elif locator == "id":
                    el = await frame.query_selector(f"#{value}")
                elif locator == "text":
                    try:
                        el = await frame.query_selector(f"//*[contains(text(), '{value}')]")
                    except Exception:
                        el = None

                # Fallback: search by other common attributes if not found
                if not el:
                    fallback_selectors = [
                        f"[name='{value}']",
                        f"[class*='{value}']",
                        f"[title*='{value}']",
                        f"[alt*='{value}']",
                        f"button:has-text('{value}')",
                        f"a:has-text('{value}')"
                    ]
                    for selector in fallback_selectors:
                        try:
                            el = await frame.query_selector(selector)
                            if el:
                                break
                        except Exception:
                            continue

                if el:
                    # Verify element is visible and clickable
                    try:
                        bbox = await el.bounding_box()
                        if bbox and bbox["width"] > 0 and bbox["height"] > 0:
                            print(f"[DEBUG] Found element in frame: {frame_path}")
                            return {
                                'element': el,
                                'frame_path': frame_path,
                                'frame': frame
                            }
                    except Exception:
                        continue

            except Exception as e:
                print(f"[DEBUG] Error searching in frame {frame_info['path']}: {e}")
                continue

        # Additional search: look for iframes directly inside modal dialogs
        print(f"[DEBUG] Searching for iframes inside modal dialogs")
        try:
            modal_selectors = [
                "[aria-modal='true']",
                "[role='dialog']",
                "[data-testid*='dialog']",
                ".fui-DialogSurface",
                "[data-tabster*='modalizer']",
                "[class*='modal']",
                "[class*='dialog']",
                "[id*='modal']",
                "[id*='dialog']"
            ]

            for modal_selector in modal_selectors:
                try:
                    modals = await page.query_selector_all(modal_selector)
                    for modal in modals:
                        try:
                            # Look for all iframes within the modal (not just direct children)
                            iframes_in_modal = await modal.query_selector_all("iframe")
                            for iframe in iframes_in_modal:
                                try:
                                    iframe_frame = await iframe.content_frame()
                                    if iframe_frame:
                                        # Wait for iframe content to load
                                        try:
                                            await iframe_frame.wait_for_load_state("domcontentloaded", timeout=5000)
                                        except Exception:
                                            pass
                                        
                                        print(f"[DEBUG] Found iframe inside modal, searching for element")

                                        # Search for the element in this iframe
                                        el = None
                                        if locator == "data-testid":
                                            el = await iframe_frame.query_selector(f"[data-testid='{value}']")
                                        elif locator == "aria-label":
                                            el = await iframe_frame.query_selector(f"[aria-label='{value}']")
                                            if not el:
                                                candidates = await iframe_frame.query_selector_all(f"[aria-label*=\"{value}\"]")
                                                if candidates:
                                                    el = candidates[0]
                                        elif locator == "placeholder":
                                            try:
                                                el = await iframe_frame.get_by_placeholder(value).element_handle()
                                            except Exception:
                                                pass
                                        elif locator == "id":
                                            el = await iframe_frame.query_selector(f"#{value}")
                                        elif locator == "text":
                                            try:
                                                el = await iframe_frame.query_selector(f"//*[contains(text(), '{value}')]")
                                            except Exception:
                                                pass

                                        # Fallback: search by other common attributes if not found
                                        if not el:
                                            fallback_selectors = [
                                                f"[name='{value}']",
                                                f"[class*='{value}']",
                                                f"[title*='{value}']",
                                                f"[alt*='{value}']",
                                                f"button:has-text('{value}')",
                                                f"a:has-text('{value}')"
                                            ]
                                            for selector in fallback_selectors:
                                                try:
                                                    el = await iframe_frame.query_selector(selector)
                                                    if el:
                                                        break
                                                except Exception:
                                                    continue

                                        if el:
                                            # Verify element is visible
                                            try:
                                                bbox = await el.bounding_box()
                                                if bbox and bbox["width"] > 0 and bbox["height"] > 0:
                                                    print(f"[DEBUG] Found element in iframe inside modal")
                                                    return {
                                                        'element': el,
                                                        'frame_path': f"modal > iframe",
                                                        'frame': iframe_frame
                                                    }
                                            except Exception:
                                                continue

                                except Exception as e:
                                    print(f"[DEBUG] Error accessing iframe in modal: {e}")
                                    continue
                        except Exception as e:
                            print(f"[DEBUG] Error searching modal {modal_selector}: {e}")
                            continue
                except Exception as e:
                    print(f"[DEBUG] Error with modal selector {modal_selector}: {e}")
                    continue

        except Exception as e:
            print(f"[DEBUG] Error in modal iframe search: {e}")

        # Additional search: look for elements directly inside modal dialogs (not in iframes)
        print(f"[DEBUG] Searching for elements directly inside modal dialogs")
        try:
            modal_selectors = [
                "[aria-modal='true']",
                "[role='dialog']",
                "[data-testid*='dialog']",
                ".fui-DialogSurface",
                "[data-tabster*='modalizer']",
                "[class*='modal']",
                "[class*='dialog']",
                "[id*='modal']",
                "[id*='dialog']"
            ]

            for modal_selector in modal_selectors:
                try:
                    modals = await page.query_selector_all(modal_selector)
                    for modal in modals:
                        try:
                            print(f"[DEBUG] Searching for element directly in modal with selector: {modal_selector}")

                            # Search for the element directly in this modal
                            el = None
                            if locator == "data-testid":
                                el = await modal.query_selector(f"[data-testid='{value}']")
                            elif locator == "aria-label":
                                el = await modal.query_selector(f"[aria-label='{value}']")
                                if not el:
                                    candidates = await modal.query_selector_all(f"[aria-label*=\"{value}\"]")
                                    if candidates:
                                        # Prefer buttons
                                        for cand in candidates:
                                            try:
                                                tag = (await cand.evaluate("el => el.tagName.toLowerCase()")) or ""
                                                role = (await cand.get_attribute("role")) or ""
                                                if tag == "button" or role == "button":
                                                    el = cand
                                                    break
                                            except Exception:
                                                continue
                                        if not el and candidates:
                                            el = candidates[0]
                            elif locator == "placeholder":
                                try:
                                    el = await modal.get_by_placeholder(value).element_handle()
                                except Exception:
                                    pass
                            elif locator == "id":
                                el = await modal.query_selector(f"#{value}")
                            elif locator == "text":
                                try:
                                    el = await modal.query_selector(f"//*[contains(text(), '{value}')]")
                                except Exception:
                                    pass

                            # Fallback: search by other common attributes if not found
                            if not el:
                                fallback_selectors = [
                                    f"[name='{value}']",
                                    f"[class*='{value}']",
                                    f"[title*='{value}']",
                                    f"[alt*='{value}']",
                                    f"button:has-text('{value}')",
                                    f"a:has-text('{value}')"
                                ]
                                for selector in fallback_selectors:
                                    try:
                                        el = await modal.query_selector(selector)
                                        if el:
                                            break
                                    except Exception:
                                        continue

                            if el:
                                # Verify element is visible
                                try:
                                    bbox = await el.bounding_box()
                                    if bbox and bbox["width"] > 0 and bbox["height"] > 0:
                                        print(f"[DEBUG] Found element directly in modal")
                                        return {
                                            'element': el,
                                            'frame_path': 'main',  # Elements in modal are still in main frame
                                            'frame': page.main_frame
                                        }
                                except Exception:
                                    continue

                        except Exception as e:
                            print(f"[DEBUG] Error searching modal {modal_selector}: {e}")
                            continue
                except Exception as e:
                    print(f"[DEBUG] Error with modal selector {modal_selector}: {e}")
                    continue

        except Exception as e:
            print(f"[DEBUG] Error in modal element search: {e}")

        return None

    async def _find_element_in_active_frame(self, frame: Page, locator: str, value: str) -> Optional[Dict[str, Any]]:
        """
        Find an element within the currently active frame or iframe using exact locators.
        This helper does not scan all frames and only matches exact step text or exact locator values.
        """
        try:
            el = None
            if locator == "data-testid":
                el = await frame.query_selector(f"[data-testid='{value}']")
            elif locator == "data-telemetry-id":
                el = await frame.query_selector(f"[data-telemetry-id='{value}']")
            elif locator == "aria-label":
                el = await frame.query_selector(f"[aria-label='{value}']")
                if not el:
                    el = await frame.query_selector(f"button[aria-label='{value}']")
                if not el:
                    el = await frame.query_selector(f"[role='button'][aria-label='{value}']")
            elif locator == "placeholder":
                try:
                    el = await frame.get_by_placeholder(value).element_handle()
                except Exception:
                    el = None
                if not el:
                    try:
                        el = await frame.get_by_label(value, exact=False).element_handle()
                    except Exception:
                        el = None
            elif locator == "id":
                el = await frame.query_selector(f"#{value}")
            elif locator == "name":
                el = await frame.query_selector(f"[name='{value}']")
            elif locator == "text":
                try:
                    el = await frame.query_selector(f"xpath=//*[normalize-space(text())='{value}']")
                except Exception:
                    el = None
                if not el:
                    try:
                        el = await frame.query_selector(f"button:has-text('{value}')")
                    except Exception:
                        el = None
                if not el:
                    try:
                        el = await frame.query_selector(f"[role='button']:has-text('{value}')")
                    except Exception:
                        el = None
            elif locator == "title":
                el = await frame.query_selector(f"[title='{value}']")
                if not el:
                    el = await frame.query_selector(f"button[title='{value}']")
            elif locator == "role":
                el = await frame.query_selector(f"[role='{value}']")
            elif locator == "xpath":
                try:
                    el = await frame.query_selector(f"xpath={value}")
                except Exception:
                    el = None

            if not el:
                return None

            try:
                bbox = await el.bounding_box()
                if not bbox or bbox.get("width", 0) <= 0 or bbox.get("height", 0) <= 0:
                    return None
            except Exception:
                return None

            return {
                'element': el,
                'frame_path': self._compute_frame_path(frame) if hasattr(self, '_compute_frame_path') else None,
                'frame': frame
            }
        except Exception as e:
            print(f"[DEBUG] _find_element_in_active_frame error: {e}")
            return None

        """
        Get detailed information about all interactive elements in the iframe for LLM analysis.
        """
        try:
            # Get all potentially interactive elements
            selectors = [
                "button", "input", "textarea", "select", "a[href]", 
                "[role='button']", "[role='textbox']", "[role='searchbox']",
                "[onclick]", "[tabindex]", "[contenteditable='true']"
            ]
            
            all_elements = []
            for selector in selectors:
                try:
                    elements = await iframe_frame.query_selector_all(selector)
                    all_elements.extend(elements)
                except Exception:
                    continue
            
            # Remove duplicates and get detailed info
            unique_elements = []
            seen_elements = set()
            
            for element in all_elements:
                try:
                    # Dedup by outerHTML slice to be stable
                    element_id = await element.evaluate("el => el.outerHTML?.slice(0,200) || ''")
                    if element_id in seen_elements:
                        continue
                    seen_elements.add(element_id)
                    
                    # Check if element is visible
                    bbox = await element.bounding_box()
                    if not bbox or bbox["width"] <= 0 or bbox["height"] <= 0:
                        continue
                    
                    # Get detailed element information
                    element_info = await element.evaluate("""
                        el => {
                            return {
                                tag: el.tagName.toLowerCase(),
                                text: el.textContent?.trim() || '',
                                placeholder: el.placeholder || '',
                                aria_label: el.getAttribute('aria-label') || '',
                                aria_labelledby: el.getAttribute('aria-labelledby') || '',
                                role: el.getAttribute('role') || '',
                                type: el.type || '',
                                id: el.id || '',
                                name: el.getAttribute('name') || '',
                                className: el.className || '',
                                href: el.href || '',
                                value: el.value || '',
                                title: el.title || '',
                                tabindex: el.tabIndex || '',
                                data_testid: el.getAttribute('data-testid') || '',
                                onclick: el.onclick ? 'has_onclick' : '',
                                position: {
                                    x: Math.round(el.getBoundingClientRect().x),
                                    y: Math.round(el.getBoundingClientRect().y),
                                    width: Math.round(el.getBoundingClientRect().width),
                                    height: Math.round(el.getBoundingClientRect().height)
                                }
                            };
                        }
                    """)
                    
                    element_info["element_index"] = len(unique_elements)
                    unique_elements.append({
                        "element_info": element_info,
                        "element_ref": element
                    })
                    
                except Exception:
                    continue
            
            # Limit to reasonable number for LLM context
            return unique_elements[:40]
            
        except Exception as e:
            print(f"[DEBUG] Error getting detailed iframe elements: {e}")
            return []

    async def _click_element_by_detailed_info(self, iframe_frame, element_data: Dict[str, Any], result: Dict[str, Any]) -> bool:
        """
        Click an element using its detailed information.
        """
        try:
            element = element_data.get("element_ref")
            element_info = element_data.get("element_info", {})
            
            if not element:
                return False
            
            clicked = await self._robust_click(element, frame=iframe_frame)
            if clicked:
                result["success"] = True
                result["details"]["action_performed"] = "click"
                result["details"]["frame"] = "iframe"
                result["details"]["element_info"] = {
                    "tag": element_info.get("tag"),
                    "text": element_info.get("text"),
                    "aria_label": element_info.get("aria_label"),
                    "placeholder": element_info.get("placeholder"),
                    "type": element_info.get("type"),
                    "id": element_info.get("id"),
                    "position": element_info.get("position")
                }
                print(f"[SUCCESS] Clicked element: {element_info.get('tag')} - {element_info.get('text') or element_info.get('aria_label') or element_info.get('placeholder')}")
                return True
            else:
                print(f"[DEBUG] Failed to click element by detailed info: {element_info.get('tag')} - {element_info.get('text')}")
                return False
            
        except Exception as e:
            print(f"[DEBUG] Error clicking element by detailed info: {e}")
            return False

    async def _handle_main_dom_fallback(self, page: Page, action: Dict[str, Any], result: Dict[str, Any]) -> bool:
        """
        Fallback to search for elements in the main DOM when not found in iframe.
        """
        try:
            step_description = action.get("description", "").lower()
            print(f"[DEBUG] Searching in main DOM for: {step_description}")
            
            # Extract key terms from the step description
            search_terms = []
            if "search" in step_description:
                search_terms.extend(["search", "searchbox", "search box", "input"])
            if "button" in step_description:
                search_terms.extend(["button", "btn"])
            if "click" in step_description:
                # Extract the target from "click on X" pattern
                import re
                click_match = re.search(r"click on ['\"]([^'\"]+)['\"]", step_description)
                if click_match:
                    target = click_match.group(1).lower()
                    search_terms.append(target)
            
            # Try different selectors in main DOM
            selectors_to_try = []
            
            # For search-related actions
            if any(term in step_description for term in ["search", "searchbox", "input"]):
                selectors_to_try.extend([
                    "input[type='search']",
                    "input[placeholder*='search' i]",
                    "input[aria-label*='search' i]",
                    "input[placeholder*='Search' i]",
                    "input[aria-label*='Search' i]",
                    "[role='searchbox']",
                    "input[type='text']",
                    "textarea"
                ])
            
            # For button-related actions
            if "button" in step_description:
                selectors_to_try.extend([
                    "button",
                    "[role='button']",
                    "input[type='button']",
                    "input[type='submit']"
                ])
            
            # Try to find elements using the selectors
            for selector in selectors_to_try:
                try:
                    elements = await page.query_selector_all(selector)
                    for element in elements:
                        try:
                            # Check if element is visible and clickable
                            bbox = await element.bounding_box()
                            if bbox and bbox["width"] > 0 and bbox["height"] > 0:
                                # Get element text and attributes for matching
                                element_text = await element.inner_text()
                                element_placeholder = await element.get_attribute("placeholder")
                                element_aria_label = await element.get_attribute("aria-label")
                                
                                # Check if this element matches our search terms
                                element_info = f"{element_text} {element_placeholder} {element_aria_label}".lower()
                                
                                if any(term in element_info for term in search_terms) or not search_terms:
                                    clicked = await self._robust_click(element, page=page)
                                    if clicked:
                                        result["success"] = True
                                        result["details"]["action_performed"] = "click"
                                        result["details"]["frame"] = "main"
                                        result["details"]["element_info"] = {
                                            "tag": await element.evaluate("el => el.tagName"),
                                            "text": element_text,
                                            "aria-label": element_aria_label,
                                            "placeholder": element_placeholder,
                                            "selector": selector
                                        }
                                        print(f"[SUCCESS] Clicked element in main DOM using selector: {selector}")
                                        return True
                                    else:
                                        continue
                        except Exception as e:
                            continue
                except Exception as e:
                    continue
            
            return False
            
        except Exception as e:
            print(f"[DEBUG] Error in main DOM fallback: {e}")
            return False

    async def _click_element_by_info(self, iframe_frame, elem_info: Dict[str, Any], result: Dict[str, Any]) -> bool:
        """Click an element based on its extracted information."""
        try:
            # Try different selectors based on available information
            selectors_to_try = []
            
            if elem_info.get("id"):
                selectors_to_try.append(f"#{elem_info['id']}")
            
            if elem_info.get("data_testid"):
                selectors_to_try.append(f"[data-testid='{elem_info['data_testid']}']")
            
            if elem_info.get("data_automation_id"):
                selectors_to_try.append(f"[data-automation-id='{elem_info['data_automation_id']}']")
            
            if elem_info.get("aria_label"):
                selectors_to_try.append(f"[aria-label='{elem_info['aria_label']}']")
            
            if elem_info.get("text"):
                text = elem_info["text"].strip()
                if text and len(text) < 50:  # Avoid very long text
                    selectors_to_try.append(f"button:has-text('{text}')")
                    selectors_to_try.append(f"[role='button']:has-text('{text}')")
            
            # Try each selector
            for selector in selectors_to_try:
                try:
                    element = await iframe_frame.query_selector(selector)
                    if element:
                        bbox = await element.bounding_box()
                        if bbox and bbox["width"] > 0 and bbox["height"] > 0:
                            clicked = await self._robust_click(element, frame=iframe_frame)
                            if clicked:
                                result["success"] = True
                                result["details"]["action_performed"] = "click"
                                result["details"]["frame"] = "iframe-analyzed"
                                result["details"]["element_info"] = elem_info
                                result["details"]["selector_used"] = selector
                                print(f"[SUCCESS] Clicked element using selector: {selector}")
                                return True
                            else:
                                continue
                except Exception:
                    continue
            
            return False
            
        except Exception as e:
            print(f"[DEBUG] Error clicking element by info: {e}")
            return False

    async def _handle_iframe_click_action(self, iframe_frame, iframe_id: str, result: Dict[str, Any]) -> bool:
        """
        Handle sophisticated click actions within iframe content based on iframe type.
        Returns True if action was successful, False otherwise.
        """
        try:
            # Determine iframe type based on ID or URL
            iframe_url = iframe_frame.url.lower()
            is_youtube = "youtube" in iframe_id.lower() or "youtube" in iframe_url
            is_office = any(app in iframe_id.lower() for app in ["office", "word", "excel", "powerpoint", "onedrive", "sharepoint"])
            is_copilot = "copilot" in iframe_id.lower() or "copilot" in iframe_url or "semanticoverview" in iframe_url
            
            if is_copilot:
                return await self._handle_copilot_iframe_click(iframe_frame, result)
            elif is_youtube:
                return await self._handle_youtube_iframe_click(iframe_frame, result)
            elif is_office:
                return await self._handle_office_iframe_click(iframe_frame, result)
            else:
                # Generic iframe handling
                return await self._handle_generic_iframe_click(iframe_frame, result)
                
        except Exception as e:
            print(f"[DEBUG] Error in iframe click handler: {e}")
            return False

    async def _handle_copilot_iframe_click(self, iframe_frame, result: Dict[str, Any]) -> bool:
        """Handle Copilot-specific iframe interactions."""
        try:
            # Copilot-specific selectors based on the structure shown in the image
            copilot_selectors = [
                # Main chat interface
                "#mainChat",
                "[id='mainChat']",
                "[role='application']",
                # Chat input and send buttons
                "input[placeholder*='message']",
                "input[placeholder*='ask']",
                "input[placeholder*='type']",
                "textarea[placeholder*='message']",
                "textarea[placeholder*='ask']",
                "textarea[placeholder*='type']",
                "[role='textbox']",
                "[contenteditable='true']",
                # Send button
                "button[aria-label*='Send']",
                "button[aria-label*='send']",
                "button:has-text('Send')",
                "button:has-text('send')",
                # Copilot-specific buttons
                "button[aria-label*='Copilot']",
                "button:has-text('Copilot')",
                # General interactive elements
                "button",
                "[role='button']",
                "[tabindex='0']"
            ]
            
            for selector in copilot_selectors:
                try:
                    elements = await iframe_frame.query_selector_all(selector)
                    for elem in elements:
                        try:
                            bbox = await elem.bounding_box()
                            if bbox and bbox["width"] > 0 and bbox["height"] > 0:
                                # Check if it's a meaningful interactive element
                                aria_label = await elem.get_attribute("aria-label")
                                text = await elem.inner_text()
                                tag = await elem.evaluate("el => el.tagName.toLowerCase()")
                                
                                # Prioritize chat-related elements
                                if (aria_label and ("send" in aria_label.lower() or "message" in aria_label.lower())) or \
                                   (text and ("send" in text.lower() or "message" in text.lower())) or \
                                   (tag in ["input", "textarea"] and ("message" in (aria_label or "").lower() or "ask" in (aria_label or "").lower())):
                                    clicked = await self._robust_click(elem, frame=iframe_frame)
                                    if clicked:
                                        result["success"] = True
                                        result["details"]["action_performed"] = "click"
                                        result["details"]["frame"] = "copilot-iframe"
                                        result["details"]["element_info"] = {
                                            "tag": tag,
                                            "aria-label": aria_label,
                                            "text": text
                                        }
                                        print(f"[SUCCESS] Clicked Copilot element: {aria_label or text or tag}")
                                        return True
                                    else:
                                        continue
                        except Exception:
                            continue
                except Exception:
                    continue
            
            return False
            
        except Exception as e:
            print(f"[DEBUG] Copilot iframe click failed: {e}")
            return False

    def _compute_frame_path(self, frame) -> str:
        """
        Compute a stable path-like identifier for a frame using child index hops from main.
        Example: "main/0/2" meaning main -> first child -> third child.
        """
        path_parts = []
        current = frame
        while current is not None:
            parent = current.parent_frame
            if parent is None:
                path_parts.append("main")
                break
            try:
                index_in_parent = parent.child_frames.index(current)
            except ValueError:
                index_in_parent = -1
            path_parts.append(str(index_in_parent))
            current = parent
        return "/".join(reversed(path_parts))

    async def login(self, page: Page):
            # Attempt login with retries; only succeed when Chat button becomes visible
            target_label = "Chat (Ctrl+Shift+2)"
            max_attempts = 3
            for attempt in range(1, max_attempts + 1):
                try:
                    await page.goto("https://teams.microsoft.com")
                    await page.wait_for_selector('input[name="loginfmt"]', timeout=20000)
                    await page.fill('input[name="loginfmt"]', self.email)
                    await page.keyboard.press('Enter')
                    await page.wait_for_selector('input[name="passwd"]', timeout=20000)
                    await page.fill('input[name="passwd"]', self.password)
                    await page.keyboard.press('Enter')

                    # Handle MFA if present (best-effort; failures are logged but do not stop login)
                    try:
                        if await page.locator('text=Approve sign in request').is_visible(timeout=5000):
                            print("[!] MFA verification screen detected.")
                            await page.wait_for_selector('#signInAnotherWay', timeout=10000)
                            await page.locator('#signInAnotherWay').click()
                            await page.wait_for_selector('text=Use a verification code', timeout=10000)
                            await page.locator('text=Use a verification code').click()

                        code_input = page.locator('[aria-label="Code"]')
                        if await code_input.is_visible(timeout=5000):
                            print("[!] MFA required. Generating OTP...")
                            mfa_secret = os.getenv("MFA_SECRET")
                            if not mfa_secret:
                                raise ValueError("MFA_SECRET environment variable not set.")

                            # Reverted to otpauth.TOTP without explicit parameters as they are not accepted.
                            totp = otpauth.TOTP(secret=mfa_secret.encode("utf-8"))
                            otp_code = totp.generate()
                            print(f"[✔] Generated OTP: {otp_code}")

                            await code_input.fill(str(otp_code))
                            await page.locator("#idSubmit_SAOTCC_Continue").click()

                        # If the "Stay signed in?" prompt appears, accept it to continue.
                        if await page.locator('#idSIButton9').is_visible(timeout=5000):
                            await page.locator('#idSIButton9').click()

                        # Give the page a chance to navigate to the main Teams UI or any intermediate step.
                        await page.wait_for_load_state('networkidle', timeout=20000)
                    except Exception as mfa_e:
                        print(f"[?] No MFA prompt or MFA handling failed: {mfa_e}")
                except Exception as e:
                    print(f"[!] Login attempt {attempt} navigation/input failed: {e}")

                # Wait until the Chat button becomes visible across any frame before marking login complete
                if await self._wait_for_aria_label_visible_across_frames(page, target_label, timeout_seconds=60):
                    self.logged_in = True
                    print("[✔] Logged into Teams Web (Playwright). Chat is visible.")
                    return
                else:
                    self.logged_in = False
                    print(f"[!] Login attempt {attempt} did not reach main UI: Chat not visible. Retrying...")
                    await page.wait_for_timeout(min(5 * attempt, 10) * 1000)

            print("[✖] All login attempts exhausted. Chat button not visible.")

    async def _wait_for_aria_label_visible_across_frames(self, page: Page, aria_label: str, timeout_seconds: int = 60) -> bool:
        """Wait until an element with the given aria-label is visible in any frame."""
        poll_interval = 0.5
        attempts = int(timeout_seconds / poll_interval)
        for _ in range(attempts):
            frames = self._collect_all_frames(page)
            for frame in frames:
                try:
                    handle = await frame.query_selector(f"[aria-label='{aria_label}']")
                except Exception:
                    handle = None
                if handle:
                    try:
                        bbox = await handle.bounding_box()
                        if bbox and bbox.get("width", 0) > 0 and bbox.get("height", 0) > 0:
                            return True
                    except Exception:
                        # If visibility check fails, continue polling
                        pass
            await asyncio.sleep(poll_interval)
        return False

    async def get_actionable_elements(self, page: Page) -> List[Dict[str, Any]]:
        """Enhanced element collection with better context and accessibility information."""
        elements = []
        frames = self._collect_all_frames(page)
        
        # First, collect iframe elements from the main page using cached iframe summaries.
        iframe_elements = await self.get_cached_iframe_paths(page)
        elements.extend(iframe_elements)
        
        for frame in frames:
            frame_ctx = {
                "frame_url": frame.url,
                "frame_name": frame.name,
                "frame_path": self._compute_frame_path(frame),
            }
            
            # Enhanced selectors for better element discovery
            selectors = [
                ("button", "button"),
                ("input", "input"),
                ("a", "link"),
                ("div[role='listitem']", "chat_item"),
                ("div[role='textbox']", "chat_textbox"),
                ("[role='button']", "role_button"),
                ("[role='tab']", "tab"),
                ("[role='menuitem']", "menu_item"),
                ("[role='option']", "option"),
                ("[role='checkbox']", "checkbox"),
                ("[role='radio']", "radio"),
                ("[role='textbox']", "textbox"),
                ("[role='combobox']", "combobox"),
                ("[role='listbox']", "listbox"),
                ("[role='grid']", "grid"),
                ("[role='row']", "row"),
                ("[role='cell']", "cell"),
                ("[tabindex='0']", "focusable"),
                ("[onclick]", "clickable"),
                ("[data-testid]", "test_element"),
                ("[data-automation-id]", "automation_element"),
                ("[title*='Send (Ctrl+Enter)']", "send_button"),
                ("[aria-label*='Send (Ctrl+Enter)']", "send_button"),
                ("[name*='send']", "send_button"),
                ("[data-testid*='schedule-message-wrapper']", "send_button"),
                ("[data-automationid='splitbuttonprimary']", "button")
            ]
            
            for selector, kind in selectors:
                try:
                    handles = await frame.query_selector_all(selector)
                except Exception:
                    handles = []
                    
                for h in handles:
                    try:
                        # Get comprehensive element information
                        element_info = {
                            "type": kind,
                            "tag": await h.evaluate("el => el.tagName.toLowerCase()"),
                            "text": await h.inner_text(),
                            "aria-label": await h.get_attribute("aria-label"),
                            "aria-labelledby": await h.get_attribute("aria-labelledby"),
                            "aria-describedby": await h.get_attribute("aria-describedby"),
                            "id": await h.get_attribute("id"),
                            "name": await h.get_attribute("name"),
                            "placeholder": await h.get_attribute("placeholder"),
                            "role": await h.get_attribute("role"),
                            "title": await h.get_attribute("title"),
                            "class": await h.get_attribute("class"),
                            "href": await h.get_attribute("href"),
                            "value": await h.get_attribute("value"),
                            "type": await h.get_attribute("type"),
                            "disabled": await h.get_attribute("disabled"),
                            "hidden": await h.get_attribute("hidden"),
                            "tabindex": await h.get_attribute("tabindex"),
                            "data-testid": await h.get_attribute("data-testid"),
                            "data-automation-id": await h.get_attribute("data-automation-id"),
                            **frame_ctx,
                        }
                        
                        # Get computed styles for visibility
                        try:
                            styles = await h.evaluate("""
                                el => {
                                    const style = window.getComputedStyle(el);
                                    return {
                                        display: style.display,
                                        visibility: style.visibility,
                                        opacity: style.opacity,
                                        position: style.position,
                                        zIndex: style.zIndex,
                                        width: style.width,
                                        height: style.height
                                    };
                                }
                            """)
                            # Filter out non-numeric CSS values before updating
                            filtered_styles = {}
                            for key, value in styles.items():
                                if key in ['display', 'visibility', 'position']:
                                    filtered_styles[key] = value
                                elif key in ['opacity', 'zIndex']:
                                    try:
                                        filtered_styles[key] = float(value) if value != 'auto' else 0
                                    except (ValueError, TypeError):
                                        filtered_styles[key] = 0
                                elif key in ['width', 'height']:
                                    try:
                                        filtered_styles[key] = float(value) if value != 'auto' else 0
                                    except (ValueError, TypeError):
                                        filtered_styles[key] = 0
                            element_info.update(filtered_styles)
                        except Exception:
                            pass
                        
                        # Get bounding box for position context
                        try:
                            bbox = await h.bounding_box()
                            if bbox:
                                element_info.update({
                                    "x": bbox["x"],
                                    "y": bbox["y"],
                                    "width": bbox["width"],
                                    "height": bbox["height"],
                                    "visible": bbox["width"] > 0 and bbox["height"] > 0
                                })
                        except Exception:
                            element_info["visible"] = False
                        
                        elements.append(element_info)
                        
                    except Exception as e:
                        # Skip problematic elements
                        continue
                        
        return elements

    async def get_page_context(self, page: Page) -> Dict[str, Any]:
        """Get comprehensive page context for LLM decision making."""
        try:
            url = page.url
            if url in self._page_context_cache:
                return self._page_context_cache[url]

            title = await page.title()
            
            # Get current page state
            elements = await self.get_actionable_elements(page)
            
            # Filter visible and actionable elements
            visible_elements = [
                el for el in elements 
                if el.get("visible", True) and 
                el.get("display") != "none" and 
                el.get("visibility") != "hidden" and
                el.get("opacity", "1") != "0"
            ]
            
            # Get current focus and active elements
            try:
                active_element = await page.evaluate("""
                    () => {
                        const active = document.activeElement;
                        if (active) {
                            return {
                                tagName: active.tagName,
                                id: active.id,
                                className: active.className,
                                ariaLabel: active.getAttribute('aria-label'),
                                textContent: active.textContent?.slice(0, 100)
                            };
                        }
                        return null;
                    }
                """)
            except Exception:
                active_element = None
            
            # Get recent action history for context (summarized to control token usage)
            recent_actions_full = self.action_history[-5:] if self.action_history else []
            recent_actions = self._summarize_recent_actions(recent_actions_full, max_actions=5)
            
            context = {
                "timestamp": datetime.now().isoformat(),
                "url": url,
                "title": title,
                "total_elements": len(elements),
                "visible_elements": len(visible_elements),
                "active_element": active_element,
                "recent_actions": recent_actions,
                "current_context": self.current_context,
                "elements_summary": self._summarize_elements(visible_elements[:50])  # Limit for LLM context
            }
            self._page_context_cache[url] = context
            
            return context
            
        except Exception as e:
            print(f"[Error] Failed to get page context: {e}")
            return {"error": str(e)}

    def _summarize_elements(self, elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create a concise summary of elements for LLM consumption."""
        summarized = []
        for el in elements:
            summary = {
                "type": el.get("type", "unknown"),
                "tag": el.get("tag", ""),
                "text": el.get("text", "")[:50],  # Limit text length
                "aria-label": el.get("aria-label", ""),
                "role": el.get("role", ""),
                # Expose stable test identifiers so the LLM (and our heuristics)
                # can prefer them over ambiguous visible text like "Create"
                "data-testid": el.get("data-testid", "") or el.get("data_testid", ""),
                "position": f"({int(float(el.get('x', 0) or 0))}, {int(float(el.get('y', 0) or 0))})",
                "size": f"{int(float(el.get('width', 0) or 0))}x{int(float(el.get('height', 0) or 0))}",
                "frame": el.get("frame_path", "main")
            }
            summarized.append(summary)
        return summarized

    def _summarize_recent_actions(self, actions: List[Dict[str, Any]], max_actions: int = 5) -> List[Dict[str, Any]]:
        """Summarize recent actions to a compact form suitable for LLM context."""
        if not actions:
            return []

        summarized: List[Dict[str, Any]] = []
        # Only keep the last max_actions entries
        for entry in actions[-max_actions:]:
            step_text = str(entry.get("step") or "")
            action_info = entry.get("action") or {}
            result_info = entry.get("result") or {}

            summarized.append({
                "step": step_text[:200],  # Limit step text length
                "action": str(action_info.get("action") or ""),
                "description": str(action_info.get("description") or "")[:150],
                "locator": str(action_info.get("locator") or ""),
                "value": str(action_info.get("value") or "")[:80],
                "success": bool(result_info.get("success", False)),
                "error": (str(result_info.get("error"))[:120] if result_info.get("error") else ""),
                "timestamp": str(entry.get("timestamp") or "")
            })

        return summarized

    def _filter_elements_for_step(self, step: str, elements_summary: List[Dict[str, Any]], max_elements: int = 15) -> List[Dict[str, Any]]:
        """Filter elements to only those relevant to the test step to reduce token usage.
        
        Args:
            step: The natural language test step
            elements_summary: List of element summaries
            max_elements: Maximum number of elements to return
            
        Returns:
            Filtered list of relevant elements
        """
        if not elements_summary:
            return []
        
        # Extract keywords from the step (remove common stop words)
        step_lower = step.lower()
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                     'of', 'with', 'by', 'from', 'as', 'is', 'are', 'was', 'were', 'be', 
                     'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 
                     'would', 'should', 'could', 'may', 'might', 'must', 'can', 'this', 
                     'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
                     'click', 'type', 'enter', 'select', 'choose', 'ensure', 'verify', 
                     'check', 'wait', 'navigate', 'go', 'open', 'close'}
        
        # Extract meaningful keywords (words longer than 2 chars, not stop words)
        words = re.findall(r'\b\w+\b', step_lower)
        keywords = [w for w in words if len(w) > 2 and w not in stop_words]
        
        if not keywords:
            # If no keywords found, return first max_elements
            return elements_summary[:max_elements]
        
        # Score elements based on keyword matches
        scored_elements = []
        for el in elements_summary:
            score = 0
            # Safely get values, converting None to empty string
            el_text_val = str(el.get("text") or "")
            el_aria_val = str(el.get("aria-label") or "")
            el_type_val = str(el.get("type") or "")
            el_tag_val = str(el.get("tag") or "")
            el_text = (el_text_val + " " + el_aria_val + " " + 
                      el_type_val + " " + el_tag_val).lower()
            
            # Check for exact keyword matches
            for keyword in keywords:
                if keyword in el_text:
                    # Higher score for matches in text/aria-label vs type/tag
                    text_aria_text = (el_text_val + " " + el_aria_val).lower()
                    if keyword in text_aria_text:
                        score += 3
                    else:
                        score += 1
            
            # Bonus for partial matches (substring)
            for keyword in keywords:
                if any(keyword in word or word in keyword for word in el_text.split() if len(word) > 3):
                    score += 1
            
            scored_elements.append((score, el))
        
        # Sort by score (highest first) and take top elements
        scored_elements.sort(key=lambda x: x[0], reverse=True)
        
        # Get top scoring elements, but ensure we have at least some elements
        filtered = [el for score, el in scored_elements if score > 0]
        
        if len(filtered) < max_elements:
            # Add some high-scoring elements even if score is 0, or fill with top elements
            remaining = max_elements - len(filtered)
            remaining_elements = [el for score, el in scored_elements[len(filtered):remaining + len(filtered)]]
            filtered.extend(remaining_elements)
        
        # Return top max_elements, ensuring we always return something
        result = filtered[:max_elements] if filtered else elements_summary[:max_elements]
        
        print(f"[DEBUG] Filtered {len(elements_summary)} elements to {len(result)} relevant elements for step: '{step[:50]}...'")
        return result
    
    def _reduce_context_for_rate_limit(self, step: str, page_context: Dict[str, Any]) -> Dict[str, Any]:
        """Create a reduced context with only relevant elements to avoid rate limits.
        
        Args:
            step: The natural language test step
            page_context: Full page context dictionary
            
        Returns:
            Reduced page context with filtered elements
        """
        # Safely get recent_actions, handling None
        recent_actions = page_context.get('recent_actions')
        if recent_actions and isinstance(recent_actions, list):
            recent_actions = recent_actions[-2:]
        else:
            recent_actions = []
        
        reduced_context = {
            "url": page_context.get('url') or 'Unknown',
            "title": page_context.get('title') or 'Unknown',
            "active_element": page_context.get('active_element') or {},
            "recent_actions": recent_actions,
            "elements_summary": self._filter_elements_for_step(step, page_context.get('elements_summary') or [], max_elements=10)
        }
        
        # Keep iframe context but reduce it
        iframe_context = page_context.get('iframe_context')
        if iframe_context:
            reduced_iframe_context = dict(iframe_context)
            # Reduce iframe details
            iframe_details = iframe_context.get('iframe_details', [])
            if iframe_details:
                # Keep only first 2 iframes and reduce their sample elements
                reduced_iframes = []
                for iframe in iframe_details[:2]:
                    reduced_iframe = dict(iframe)
                    fresh_analysis = iframe.get("fresh_analysis")
                    if fresh_analysis and isinstance(fresh_analysis, dict) and fresh_analysis.get("sample_content_elements"):
                        # Filter sample elements based on step
                        sample_elements = fresh_analysis.get("sample_content_elements", [])
                        if sample_elements:
                            filtered_samples = self._filter_elements_for_step(step, sample_elements, max_elements=5)
                            reduced_iframe["fresh_analysis"] = {
                                **fresh_analysis,
                                "sample_content_elements": filtered_samples
                            }
                    reduced_iframes.append(reduced_iframe)
                reduced_iframe_context['iframe_details'] = reduced_iframes
            reduced_context["iframe_context"] = reduced_iframe_context
        
        return reduced_context

    async def map_natural_step_to_action(self, step: str, page_context: Dict[str, Any]) -> Dict[str, Any]:
        """Map natural language step to actionable element using LLM intelligence.

        NOTE: Certain verification-style steps are handled **without** calling the LLM.
        For example, steps like:

            Verify "New Agent" text is visible
            Verify that "Welcome" text is visible on screen
            Verify "Some label" on screen

        are mapped directly to the special ``verify_ocr`` action so that we can
        take a screenshot and run AI-based OCR to confirm the text, skipping
        the usual LLM mapping overhead.
        """

        # ------------------------------------------------------------------
        # 1) Short‑circuit mapping for OCR verification steps (NO LLM CALL)
        # ------------------------------------------------------------------
        try:
            # Look for patterns like:
            #   Verify "New Agent" text is visible
            #   Verify that "New Agent" is visible on screen
            #   Verify "New Agent" on screen
            verify_match = re.search(
                r'verify\s+(?:that\s+)?[\"“\'](.+?)[\"”\'].*?(?:text\s+)?(?:is\s+visible|on\s+screen)?',
                step,
                re.IGNORECASE,
            )
            if verify_match:
                target_text = verify_match.group(1).strip()
                # Build action data directly, bypassing LLM
                action_data: Dict[str, Any] = {
                    "action": "verify_ocr",
                    "locator": "screen_text",
                    "value": target_text,
                    "description": f"Verify via OCR that '{target_text}' is visible on the screen",
                    "confidence": 1.0,
                    "reasoning": (
                        "Rule-based mapping: direct OCR verification for quoted text in the step, "
                        "skipping LLM mapping."
                    ),
                    "timestamp": datetime.now().isoformat(),
                    "step": step,
                }
                print(f"[INFO] Rule-based mapping: OCR verification for text: '{target_text}'")
                return action_data
        except Exception as verify_err:
            print(f"[DEBUG] Error while detecting direct verify-ocr pattern: {verify_err}")

        # ------------------------------------------------------------------
        # RULE-BASED: Click on Create button (PublishAgentButton)
        # ------------------------------------------------------------------
        try:
            if "click" in step.lower() and "create" in step.lower() and "button" in step.lower():
                print(f"[INFO] Detected 'Click on Create button' - using strict data-telemetry-id selector")
                action_data = {
                    "action": "click",
                    "locator": "xpath",
                    "value": "//button[@data-telemetry-id='PublishAgentButton.Button']",
                    "description": "Click the Create button using data-telemetry-id='PublishAgentButton.Button'",
                    "confidence": 0.99,
                    "reasoning": "Rule-based mapping: Direct XPath for PublishAgentButton with strict attribute match",
                    "timestamp": datetime.now().isoformat(),
                    "step": step,
                    "frame_path": None  # Will be set by execute_action if needed
                }
                print(f"[INFO] Rule-based mapping: Click Create button with XPath {action_data['value']}")
                return action_data
        except Exception as create_err:
            print(f"[DEBUG] Error detecting Create button pattern: {create_err}")

        # ------------------------------------------------------------------
        # RULE-BASED: Click on Apply button (in dialogs)
        # ------------------------------------------------------------------
        try:
            if "click" in step.lower() and "apply" in step.lower() and "button" in step.lower():
                print(f"[INFO] Detected 'Click on Apply button' - using text-based selector for dialog")
                action_data = {
                    "action": "click",
                    "locator": "text",
                    "value": "Apply",
                    "description": "Click the Apply button in the dialog",
                    "confidence": 0.95,
                    "reasoning": "Rule-based mapping: Direct text match for Apply button, typically in modal dialogs",
                    "timestamp": datetime.now().isoformat(),
                    "step": step
                }
                print(f"[INFO] Rule-based mapping: Click Apply button with text locator")
                return action_data
        except Exception as apply_err:
            print(f"[DEBUG] Error detecting Apply button pattern: {apply_err}")

        # ------------------------------------------------------------------
        # RULE-BASED: Type into Grounding Menu input (URL/name/files input)
        # ------------------------------------------------------------------
        try:
            step_lower = step.lower()
            if any(keyword in step_lower for keyword in ["enter a url", "drop files", "grounding menu", "ground"]):
                # Match the specific grounding menu input placeholder
                if "enter a url or name or drop files" in step_lower or "enter a url" in step_lower:
                    # Check if this is a TYPE action (step contains "type" keyword)
                    if "type" in step_lower:
                        # Extract the text/URL to be typed from the step
                        # Pattern: Type "<text>" in textarea/input with placeholder ...
                        quoted_match = re.search(r'[Tt]ype\s+["\']([^"\']+)["\']', step)
                        if quoted_match:
                            text_to_type = quoted_match.group(1).strip()
                            print(f"[INFO] Detected 'Type into Grounding Menu input' - extracted text: {text_to_type[:50]}...")
                            action_data = {
                                "action": "type",
                                "locator": "data-telemetry-id",
                                "value": "GroundingMenu.InputClicked",
                                "input_text": text_to_type,
                                "description": f"Type URL/text into grounding menu input field: {text_to_type[:80]}...",
                                "confidence": 0.99,
                                "reasoning": "Rule-based mapping: Type action into grounding menu input detected using stable data-telemetry-id selector",
                                "timestamp": datetime.now().isoformat(),
                                "step": step,
                                "fallback_xpath": "//input[@data-telemetry-id='GroundingMenu.InputClicked']"
                            }
                            print(f"[INFO] Rule-based mapping: Type into grounding menu input with data-telemetry-id")
                            return action_data
                    else:
                        # Just a click action if no "type" keyword
                        print(f"[INFO] Detected 'Grounding Menu input' - using data-telemetry-id selector")
                        action_data = {
                            "action": "click",
                            "locator": "data-telemetry-id",
                            "value": "GroundingMenu.InputClicked",
                            "description": "Click on the grounding menu input field (Enter a URL or name or drop files here)",
                            "confidence": 0.98,
                            "reasoning": "Rule-based mapping: Grounding menu input detected using stable data-telemetry-id selector",
                            "timestamp": datetime.now().isoformat(),
                            "step": step,
                            "fallback_xpath": "//input[@data-telemetry-id='GroundingMenu.InputClicked']",
                            "fallback_id": "field-r1av__control"
                        }
                        print(f"[INFO] Rule-based mapping: Click grounding menu input with data-telemetry-id")
                        return action_data
        except Exception as ground_err:
            print(f"[DEBUG] Error detecting grounding menu pattern: {ground_err}")

        # ------------------------------------------------------------------
        # 2a) Cache lookup — avoid LLM call when result is already known
        # ------------------------------------------------------------------
        try:
            # --- Context-aware cache (high-confidence) ---
            cache_key = self._build_action_cache_key(step, page_context)
            if cache_key in self._action_cache:
                cached = self._action_cache[cache_key]
                cached["confidence"] = min(1.0, float(cached.get("confidence", 0.9)) + 0.05)
                cached["reasoning"] = (cached.get("reasoning") or "") + " [context-cache hit]"
                self.cache_hit_count += 1
                self.context_cache_hit_count += 1
                # Estimate ~500 input + 100 output tokens saved per avoided LLM call
                tokens_saved = 600
                self.total_cache_hit_tokens_saved += tokens_saved
                if (self.cache_hit_count + self.llm_request_count) % 5 == 0:
                    print(f"[CACHE] Hits: {self.cache_hit_count} | LLM calls: {self.llm_request_count} | Tokens saved: {self.total_cache_hit_tokens_saved:,}")
                print(f"[CACHE] Context-cache hit for step: {step[:60]}")
                return cached

            # --- Step-only fallback cache (cross-test reuse, slightly lower confidence) ---
            step_key = self._normalize_step(step)
            if step_key and step_key in self._step_cache:
                cached = dict(self._step_cache[step_key])
                cached["confidence"] = max(0.0, float(cached.get("confidence", 0.85)) - 0.05)
                cached["reasoning"] = (cached.get("reasoning") or "") + " [step-cache hit]"
                self.cache_hit_count += 1
                self.cross_test_cache_hit_count += 1
                tokens_saved = 600
                self.total_cache_hit_tokens_saved += tokens_saved
                if (self.cache_hit_count + self.llm_request_count) % 5 == 0:
                    print(f"[CACHE] Hits: {self.cache_hit_count} | LLM calls: {self.llm_request_count} | Tokens saved: {self.total_cache_hit_tokens_saved:,}")
                print(f"[CACHE] Step-cache hit for step: {step[:60]}")
                return cached
        except Exception as cache_lookup_err:
            print(f"[CACHE] Cache lookup error (continuing to LLM): {cache_lookup_err}")

        # ------------------------------------------------------------------
        # 2) Default: use LLM to map step to action
        # ------------------------------------------------------------------
        # Build comprehensive prompt for LLM
        system_prompt = """You are an intelligent web automation AI that converts natural language test steps into precise element actions.

        Your task is to analyze a natural language step and find the most appropriate element on the page to interact with.

        CRITICAL RULES:
        1. ALWAYS prefer accessibility-first selectors (aria-label, role, aria-labelledby)
        2. Use semantic selectors over technical ones (prefer \"Chat\" over \"button[3]\")
        3. Consider the user's intent and context from recent actions
        4. Return ONLY valid JSON with the exact format specified
        5. If multiple elements match, choose the most semantically appropriate one
        6. For navigation elements, prefer exact matches over similar ones
        7. For Apps navigation button, use XPath locator: //span[contains(text(), 'Apps')]
        8. Do NOT click Calendar or Chat navigation when targeting Apps - only click elements that contain 'Apps'
        9. Use XPath only when other locators fail or for specific complex selectors
        10. **IFRAME HANDLING**: If the step involves interacting with embedded apps (like Copilot Studio, YouTube, Office apps), you MUST:
            a) Choose the correct iframe using the iframe_details provided.
            b) Set \"frame_path\" to that iframe's frame_path (e.g., \"main > cacheable-iframe:... > copilot-studio-iframe\").
            c) Set \"locator\" to a standard element locator INSIDE that iframe: \"data-testid\", \"aria-label\", \"placeholder\", \"id\" or \"text\".
            d) Set \"value\" to the exact attribute value from the chosen element (for \"text\" use its short visible label).
        11. Do NOT use \"iframe_path\" or \"iframe_id\" as the element locator. Use \"frame_path\" only to indicate which iframe to look in.
        12. Always pick a concrete element from the iframe's sample_elements when iframe_context is available.
        13. The description should still be human-readable, but automation will use only \"frame_path\", \"locator\" and \"value\" to find the element.
        14. Prefer \"data-testid\" if present; otherwise prefer \"aria-label\", then \"placeholder\", then \"id\", then short \"text\".
        15. If in a step \"text\" word is mentioned (e.g., Click on \"Agent Testing\" text`), then prefer the text as a locator in the response and in the \"\" the text locator value is mentioned.
        16. When the step is to click on a button like "Copilot (Ctrl+Shift+6)", ALWAYS prefer the aria-label as the locator, and set the value to the exact aria-label in double quotes (e.g., locator: aria-label, value: "Copilot (Ctrl+Shift+6)").
        17. When the step is to click on a button like "Open navigation panel", ALWAYS prefer the aria-label as the locator, and set the value to the exact aria-label in double quotes (e.g., locator: aria-label, value: "Open navigation panel").
        18. When the step is to click on a button like "Select", ALWAYS prefer the aria-label as the locator and set the value to the exact aria-label in double quotes (e.g., locator: aria-label, value: "Select"). If the aria-label is missing, prefer the name attribute or data-automationid as a fallback, still using the exact value in double quotes.
        Available element types: button, input, link, tab, menu_item, checkbox, radio, textbox, combobox, listbox, grid, row, cell, focusable, clickable, iframe

        Return format:
        {
        "action": "click" | "type" | "hover" | "scroll" | "press" | "wait",
        "locator": "aria-label" | "title" | "name" | "role" | "text" | "placeholder" | "id" | "data-testid" | "xpath" | "keyboard" | "page",
        "value": "exact locator value (or key for press, e.g. 'Enter' or 'Control+Enter')",
        "frame_path": "frame path string for iframe actions, or omitted for main frame",
        "count": number (optional; only for press; default 1),
        "input_text": "text to type (only for type action)",
        "description": "human-readable description",
        "confidence": 0.0-1.0,
        "reasoning": "why this element was chosen"
        }

        For keyboard presses, set locator to "keyboard" and put the key or key chord in "value" (e.g., "Enter", "Control+Enter"). If multiple presses are needed, set "count" accordingly (e.g., 3).

        For iframe-based actions (embedded apps), set frame_path to the appropriate iframe's frame_path and choose locator/value from that iframe's element attributes."""

        # Helper function to build user prompt from context
        def build_user_prompt(context: Dict[str, Any], use_reduced: bool = False) -> str:
            """Build user prompt from page context. If use_reduced is True, use filtered elements."""
            if use_reduced:
                # Use reduced context with filtered elements
                elements_summary = self._filter_elements_for_step(step, context.get('elements_summary', []), max_elements=10)
                max_iframes = 2
                max_sample_elements = 5
            else:
                # Use full context
                elements_summary = context.get('elements_summary', [])[:20]
                max_iframes = 3
                max_sample_elements = 10
            
            # Safely get context values, handling None
            url = context.get('url') or 'Unknown'
            title = context.get('title') or 'Unknown'
            active_element = context.get('active_element') or {}
            recent_actions = context.get('recent_actions')
            if not isinstance(recent_actions, list):
                recent_actions = []
            
            prompt = f"""Test Step: "{step}"
            Current Page Context:
            - URL: {url}
            - Title: {title}
            - Active Element: {json.dumps(active_element, indent=2)}
            - Recent Actions: {json.dumps(recent_actions, indent=2)}

            Available Elements (showing {len(elements_summary)}):
            {json.dumps(elements_summary, indent=2)}"""

            # If a previous LLM-chosen action failed, provide that information
            previous_action = context.get("previous_action")
            if previous_action:
                # Safely get values, converting None to empty string
                prev_locator = str(previous_action.get('locator') or "")
                prev_value = str(previous_action.get('value') or "")
                prev_description = str(previous_action.get('description') or "")
                prompt += f"""
                Previous attempt (FAILED, choose a different locator this time):
                - Locator type: {prev_locator}
                - Locator value: {prev_value}
                - Description: {prev_description}

                IMPORTANT: The previous locator did NOT find any element. For this new attempt,
                you MUST pick a different locator strategy and/or value (for example, switch
                from aria-label to data-testid, id, placeholder or text, or target a different
                but equivalent element that satisfies the step). Do NOT reuse the same locator
                type+value combination."""

            # Add iframe context if available
            iframe_context = context.get('iframe_context')
            if iframe_context and iframe_context.get('accessible_iframes', 0) > 0:
                detailed_iframe_info = []
                for iframe in iframe_context.get('iframe_details', [])[:max_iframes]:
                    # Safely get values, handling None
                    iframe_detail = {
                        "id": iframe.get("id") or "",
                        "name": iframe.get("name") or "",
                        "title": iframe.get("title") or "",
                        "data_appid": iframe.get("data_appid") or "",
                        "visible": iframe.get("visible", False),
                        "content_accessible": iframe.get("content_accessible", False),
                        "frame_path": iframe.get("frame_path") or "main",
                        "depth": iframe.get("depth", 0),
                        "nested_iframes_count": iframe.get("nested_iframes_count", 0)
                    }
                    
                    fresh_analysis = iframe.get("fresh_analysis")
                    if fresh_analysis and isinstance(fresh_analysis, dict) and fresh_analysis.get("sample_content_elements"):
                        raw_samples = fresh_analysis.get("sample_content_elements", [])
                        if raw_samples:
                            # Optionally filter samples based on the step when using reduced context
                            if use_reduced:
                                raw_samples = self._filter_elements_for_step(step, raw_samples, max_elements=max_sample_elements)
                            else:
                                raw_samples = raw_samples[:max_sample_elements]

                            # Heavily summarize iframe sample elements to avoid huge token usage
                            summarized_samples = []
                            for el in raw_samples:
                                text_val = str(el.get("text") or "")[:80]
                                aria_val = str(el.get("aria_label") or el.get("aria-label") or "")[:80]
                                summarized_samples.append({
                                    "tag": el.get("tag", ""),
                                    "role": el.get("role", ""),
                                    "text": text_val,
                                    "aria-label": aria_val,
                                    "id": el.get("id", ""),
                                    "data-testid": el.get("data_testid") or el.get("data-testid") or ""
                                })

                            iframe_detail["sample_elements"] = summarized_samples
                        iframe_detail["total_interactive_elements"] = fresh_analysis.get("content_elements_count", 0)
                    
                    detailed_iframe_info.append(iframe_detail)
                
                prompt += f"""

                IFRAME CONTEXT (CRITICAL FOR DECISION MAKING):
                - Total iframes detected (including nested): {iframe_context.get('iframes_detected', 0)}
                - Accessible iframes: {iframe_context.get('accessible_iframes', 0)}

                iframe Details with Sample Elements (includes frame_path for nested iframes):
                {json.dumps(detailed_iframe_info, indent=2)}

                IMPORTANT: If the test step involves interacting with embedded apps (like Copilot Studio, YouTube, Office apps):
                - Choose the correct iframe using frame_path from above.
                - For that iframe, choose a specific element from its sample_elements and set locator/value from its attributes (prefer data-testid, then aria-label, placeholder, id, text).
                - Set frame_path to that iframe's frame_path so the automation scopes element search correctly."""

            prompt += """
            Based on the test step and available elements (including iframe context if present), determine the best action to take.
            Focus on semantic meaning and user intent rather than technical implementation details.
            If iframe context is available, prioritize iframe-based actions for embedded app interactions."""
                        
            return prompt
        # Build initial user prompt with full context
        user_prompt = build_user_prompt(page_context, use_reduced=False)
        current_context = page_context

        # --- Prompt trimming / token optimisation ---
        try:
            self.prompt_length_before_trim = len(user_prompt)
            user_prompt = truncate_text_to_token_limit(user_prompt, 1800)
            self.prompt_length_after_trim = len(user_prompt)
            trim_chars_saved = self.prompt_length_before_trim - self.prompt_length_after_trim
            trim_tokens_saved = trim_chars_saved // 4
            self.total_prompt_trim_tokens_saved += trim_tokens_saved
        except Exception as trim_err:
            print(f"[CACHE] Prompt trim failed (using original): {trim_err}")

        # --- LLM request tracking ---
        self.llm_request_count += 1
        print(f"[LLM] Request #{self.llm_request_count} for step: {step[:80]}")

        # Track the last successful LLM response across retries
        response = None

        try:
            # Add retry logic for rate limiting
            max_retries = 5  # Increased retries
            base_retry_delay = 10  # Start with 10 seconds (increased from 2)
            
            for attempt in range(max_retries):
                try:
                    response = self.client.chat.completions.create(
                        model=os.getenv("AZURE_OPENAI_DEPLOYMENT", "humanjudgementmodel"),
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        temperature=0.1,  # Low temperature for consistent results
                        max_tokens=500
                    )
                    break  # Success, exit retry loop
                
                except Exception as e:
                    error_str = str(e)
                    if self._is_rate_limit_error(e) and attempt < max_retries - 1:
                        # On rate limit, reduce context for next attempt
                        if attempt == 0:
                            print(f"[WARN] Rate limit hit (attempt {attempt + 1}/{max_retries}). Reducing context to relevant elements only...")
                            current_context = self._reduce_context_for_rate_limit(step, page_context)
                            user_prompt = build_user_prompt(current_context, use_reduced=True)
                        
                        # Try to extract suggested wait time from error message
                        suggested_wait = self._extract_wait_time_from_error(e)
                        if suggested_wait:
                            retry_delay = suggested_wait
                            print(f"[WARN] Rate limit hit (attempt {attempt + 1}/{max_retries}). API suggests waiting {suggested_wait} seconds...")
                        else:
                            # Use exponential backoff with longer base delay
                            retry_delay = base_retry_delay * (2 ** attempt)
                        print(f"[WARN] Rate limit hit (attempt {attempt + 1}/{max_retries}), waiting {retry_delay} seconds...")
                        
                        await asyncio.sleep(retry_delay)
                        continue
                    elif "context_length_exceeded" in error_str or "maximum context length" in error_str:
                        print(f"[WARN] Context length exceeded, falling back to filtered context based on step...")
                        # Fall back to filtered context with only relevant elements
                        reduced_context = self._reduce_context_for_rate_limit(step, page_context)
                        simplified_user_prompt = build_user_prompt(reduced_context, use_reduced=True)
                        
                        # Retry simplified context with rate limit handling
                        fallback_base_delay = 10
                        for fallback_attempt in range(max_retries):
                            try:
                                response = self.client.chat.completions.create(
                                    model=os.getenv("AZURE_OPENAI_DEPLOYMENT", "humanjudgementmodel"),
                                    messages=[
                                        {"role": "system", "content": system_prompt},
                                        {"role": "user", "content": simplified_user_prompt}
                                    ],
                                    temperature=0.1,
                                    max_tokens=500
                                )
                                break  # Success with simplified context
                            except Exception as fallback_e:
                                if self._is_rate_limit_error(fallback_e) and fallback_attempt < max_retries - 1:
                                    # Try to extract suggested wait time from error message
                                    suggested_wait = self._extract_wait_time_from_error(fallback_e)
                                    if suggested_wait:
                                        fallback_retry_delay = suggested_wait
                                        print(f"[WARN] Rate limit hit in fallback (attempt {fallback_attempt + 1}/{max_retries}). API suggests waiting {suggested_wait} seconds...")
                                    else:
                                        # Use exponential backoff with longer base delay
                                        fallback_retry_delay = fallback_base_delay * (2 ** fallback_attempt)
                                        print(f"[WARN] Rate limit hit in fallback (attempt {fallback_attempt + 1}/{max_retries}), waiting {fallback_retry_delay} seconds...")
                                    
                                    await asyncio.sleep(fallback_retry_delay)
                                    continue
                                else:
                                    print(f"[Error] Even simplified context failed: {fallback_e}")
                                    # If simplified context also fails for non-rate-limit reasons,
                                    # propagate the error so we can fall back to rule-based mapping.
                                    raise fallback_e
                        # If we reached here via a successful simplified call, response is set and we can exit
                        break  # Exit outer retry loop after handling context length error
                    else:
                        # Re-raise the exception if it's not a 429 or context length issue
                        raise e
            
            # If we never obtained a successful response, fall back to rule-based mapping
            if response is None:
                raise Exception("LLM mapping failed: no successful response after retries")
            
            result = response.choices[0].message.content.strip()
            print(f"[LLM ACTION RAW] {result}")
            
            # Clean up the response - remove markdown formatting if present
            if result.startswith("```json"):
                result = result.replace("```json", "").replace("```", "").strip()
            
            # Parse JSON response
            action_data = json.loads(result)
            
            # Validate required fields
            required_fields = ["action", "locator", "value", "description"]
            for field in required_fields:
                if field not in action_data:
                    raise ValueError(f"Missing required field: {field}")
            
            # Add metadata
            action_data["timestamp"] = datetime.now().isoformat()
            action_data["step"] = step
            
            # Heuristics driven by the step text
            step_lower = step.lower()

            # OCR-BASED VERIFICATION: if the step is a visual verification like
            #   Verify "New Agent" text is visible
            # or
            #   Verify that "New Agent" text is visible
            # then convert the action into a special verify_ocr action so we can
            # take a screenshot and let a vision model confirm the text.
            try:
                verify_match = re.search(
                    r'verify\\s+(?:that\\s+)?[\\\"“\\\'](.+?)[\\\"”\\\']\\s+(?:text\\s+)?is\\s+visible',
                    step,
                    re.IGNORECASE,
                )
                if verify_match:
                    target_text = verify_match.group(1).strip()
                    action_data["action"] = "verify_ocr"
                    action_data["locator"] = "screen_text"
                    action_data["value"] = target_text
                    action_data["description"] = (
                        f"Verify via OCR that '{target_text}' is visible on the screen"
                    )
                    action_data["reasoning"] = (
                        "OCR-based verification is more reliable for checking visible text "
                        "than DOM-only inspection, especially inside complex iframes."
                    )
                    print(
                        f"[INFO] Mapped verification step to OCR-based check for text: '{target_text}'"
                    )
            except Exception as verify_err:
                print(f"[DEBUG] Error while detecting verify-ocr pattern: {verify_err}")

            # Generic disambiguation: if the LLM chose a plain text locator like "Create",
            # but there is a unique matching element with a stable data-testid in the
            # current page context, promote the locator to data-testid. This keeps the
            # LLM's semantic choice ("Create" in this case) while making the selector
            # precise and robust.
            try:
                if action_data.get("locator") == "text" and isinstance(action_data.get("value"), str):
                    value_text = action_data["value"].strip().lower()
                    if value_text:
                        elements_summary = page_context.get("elements_summary") or []

                        # Find elements whose visible text matches the requested value
                        matching = [
                            el for el in elements_summary
                            if isinstance(el, dict)
                            and str(el.get("text", "")).strip().lower() == value_text
                        ]

                        # Among those, prefer ones that expose a data-testid
                        with_testid = [
                            el for el in matching
                            if str(el.get("data-testid") or "").strip() != ""
                        ]

                        # If there is exactly one such candidate, upgrade the locator
                        if len(with_testid) == 1:
                            chosen = with_testid[0]
                            new_testid = str(chosen.get("data-testid"))
                            if new_testid:
                                print(
                                    f"[DEBUG] Promoting locator from text='{action_data['value']}' "
                                    f"to data-testid='{new_testid}' based on unique DOM match"
                                )
                                action_data["locator"] = "data-testid"
                                action_data["value"] = new_testid
            except Exception as promo_err:
                # Heuristic should never break the main flow
                print(f"[DEBUG] Error during locator promotion heuristic: {promo_err}")
            
            # IFRAME-BASED ACTIONS: Handle embedded apps like YouTube, Office apps, etc.
            # Detect YouTube-related actions
            if any(keyword in step_lower for keyword in ["youtube", "video", "play", "watch", "search video"]):
                # Look for YouTube iframe in the page context
                iframe_elements = [el for el in page_context.get("elements_summary", []) if el.get("type") == "iframe"]
                youtube_iframe = None
                for iframe in iframe_elements:
                    if iframe.get("data_appid") and "youtube" in iframe.get("data_appid", "").lower():
                        youtube_iframe = iframe
                        break
                    elif iframe.get("title") and "youtube" in iframe.get("title", "").lower():
                        youtube_iframe = iframe
                        break
                
                if youtube_iframe and youtube_iframe.get("id"):
                    action_data["action"] = "click"
                    action_data["locator"] = "iframe_id"
                    action_data["value"] = youtube_iframe["id"]
                    action_data["description"] = f"Interact with YouTube app in iframe {youtube_iframe['id']}"
                    action_data["reasoning"] = "Override: YouTube app interaction detected, targeting iframe content"
                    action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.9)
            
            # Detect Copilot-related actions
            elif any(keyword in step_lower for keyword in ["copilot", "message copilot", "ask copilot", "chat with copilot"]):
                # Look for Copilot-related iframes
                iframe_elements = [el for el in page_context.get("elements_summary", []) if el.get("type") == "iframe"]
                copilot_iframe = None
                for iframe in iframe_elements:
                    if (iframe.get("title") and "copilot" in iframe.get("title", "").lower()) or \
                       (iframe.get("data_appid") and "copilot" in iframe.get("data_appid", "").lower()) or \
                       (iframe.get("src") and "semanticoverview" in iframe.get("src", "").lower()):
                        copilot_iframe = iframe
                        break
                
                if copilot_iframe and copilot_iframe.get("id"):
                    action_data["action"] = "click"
                    action_data["locator"] = "iframe_id"
                    action_data["value"] = copilot_iframe["id"]
                    action_data["description"] = f"Interact with Copilot app in iframe {copilot_iframe['id']}"
                    action_data["reasoning"] = "Override: Copilot app interaction detected, targeting iframe content"
                    action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.9)
            
            # Detect other embedded app actions
            elif any(keyword in step_lower for keyword in ["office", "word", "excel", "powerpoint", "onedrive", "sharepoint"]):
                # Look for Office-related iframes
                iframe_elements = [el for el in page_context.get("elements_summary", []) if el.get("type") == "iframe"]
                office_iframe = None
                for iframe in iframe_elements:
                    if iframe.get("data_appid") and any(app in iframe.get("data_appid", "").lower() for app in ["office", "word", "excel", "powerpoint", "onedrive", "sharepoint"]):
                        office_iframe = iframe
                        break
                
                if office_iframe and office_iframe.get("id"):
                    action_data["action"] = "click"
                    action_data["locator"] = "iframe_id"
                    action_data["value"] = office_iframe["id"]
                    action_data["description"] = f"Interact with Office app in iframe {office_iframe['id']}"
                    action_data["reasoning"] = "Override: Office app interaction detected, targeting iframe content"
                    action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.9)
            
            # Generic iframe interaction detection
            elif any(keyword in step_lower for keyword in ["iframe", "embedded", "app content", "within the app"]):
                # Look for any accessible iframe
                iframe_elements = [el for el in page_context.get("elements_summary", []) if el.get("type") == "iframe" and el.get("visible", False)]
                if iframe_elements:
                    target_iframe = iframe_elements[0]  # Use the first visible iframe
                    action_data["action"] = "click"
                    action_data["locator"] = "iframe_id"
                    action_data["value"] = target_iframe["id"]
                    action_data["description"] = f"Interact with embedded app in iframe {target_iframe['id']}"
                    action_data["reasoning"] = "Override: Generic iframe interaction detected"
                    action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.8)
            
            # Explicit quoted app name anywhere with mention of search results → XPath on span text
            try:
                has_results_context = re.search(r"\b(search\s*results|results)\b", step_lower)
                quoted = re.search(r"['\"]([^'\"]+)['\"]", step)
                if has_results_context and quoted:
                    raw_name = quoted.group(1).strip()
                    app_name_for_xpath = raw_name
                    action_data["action"] = "click"
                    action_data["locator"] = "xpath"
                    # Build clean XPath without stray spaces/periods
                    action_data["value"] = f"//span[contains(text(), '{app_name_for_xpath}')]"
                    action_data["description"] = f"Click {app_name_for_xpath} app item by span text"
                    action_data["reasoning"] = "Override: Use XPath on span text when quoted app name is provided with search results context"
                    action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.96)
            except Exception:
                pass
            
            # Detect pattern: Click <App> app from the (search results) list
            try:
                app_match = re.search(r"click\s+(?:on\s+)?(?:the\s+)?([^'\"]+?)\s+app\s+(?:from|in)\s+(?:the\s+)?(?:search results|list|apps list|apps store|add a tab)", step_lower)
                if app_match:
                    app_name = app_match.group(1).strip().strip('.')
                    # Normalize common filler words (e.g., 'the') accidentally captured
                    app_name = re.sub(r"\b(app|from|list|search results)\b", "", app_name, flags=re.IGNORECASE).strip()
                    # Title-case the app name as it typically appears
                    normalized_name = app_name.title()
                    action_data["action"] = "click"
                    action_data["locator"] = "app_store_item"
                    action_data["value"] = normalized_name
                    action_data["description"] = f"Click {normalized_name} app card from results list"
                    action_data["reasoning"] = "Override: Target Teams store item cards by data-testid instead of generic text"
                    action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.92)
            except Exception:
                pass

            # Detect pattern: Click the first app from the list / first result
            try:
                first_match = re.search(r"click\s+(?:on\s+)?(?:the\s+)?first\s+(?:app|result)\s+(?:from|in)\s+(?:the\s+)?(search results|list|apps list|apps store|add a tab)", step_lower)
                if first_match:
                    action_data["action"] = "click"
                    action_data["locator"] = "app_store_item_index"
                    action_data["value"] = 0  # zero-based index for the first item
                    action_data["description"] = "Click the first app card from results list"
                    action_data["reasoning"] = "Override: Select first visible Teams store item card by index"
                    action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.9)
            except Exception:
                pass
        
            # Prefer visible button text for dialog CTA buttons
            if ("click" in step_lower and " open" in step_lower) or step_lower.strip() == "open" or "'open'" in step_lower:
                action_data["action"] = "click"
                action_data["locator"] = "data-testid"
                action_data["value"] = "open-app"
                action_data["description"] = action_data.get("description", "Click Open button by data-testid")
                action_data["reasoning"] = "Override: Use data-testid 'open-app' for Teams app launch CTA"
                action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.95)
            elif "try it out" in step_lower or ("try it" in step_lower and "button" in step_lower):
                action_data["action"] = "click"
                action_data["locator"] = "data-testid"
                action_data["value"] = "try-it-button"
                action_data["description"] = action_data.get("description", "Click Try it out button by data-testid")
                action_data["reasoning"] = "Override: Use data-testid 'try-it-button' for Teams app trial CTA"
                action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.95)
            elif ("click" in step_lower and " add" in step_lower) or step_lower.strip() == "add" or "'add'" in step_lower:
                action_data["action"] = "click"
                # Prefer aria-label Add, many dialogs use aria-label 'Add' or 'Add <App>'
                action_data["locator"] = "aria-label"
                action_data["value"] = "Add"
                action_data["description"] = action_data.get("description", "Click Add button by aria-label")
                action_data["reasoning"] = "Override: Use aria-label 'Add' for install CTA"
                action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.85)
            elif ("click" in step_lower and " save" in step_lower) or step_lower.strip() == "save" or "'save'" in step_lower:
                action_data["action"] = "click"
                # Save buttons typically have visible text content
                action_data["locator"] = "text"
                action_data["value"] = "Save"
                action_data["description"] = action_data.get("description", "Click Save button by text content")
                action_data["reasoning"] = "Override: Use text 'Save' for save button"
                action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.9)
            elif ("click" in step_lower and " preview" in step_lower) or step_lower.strip() == "preview" or "'preview'" in step_lower:
                action_data["action"] = "click"
                action_data["locator"] = "text"
                action_data["value"] = action_data.get("value", "Preview") or "Preview"
                action_data["description"] = action_data.get("description", "Click Preview button by text content")
                action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.85)
            elif ("click" in step_lower and " send" in step_lower) or step_lower.strip() == "send" or "'send'" in step_lower:
                action_data["action"] = "click"
                # Prefer title first (common in Teams send buttons), fallback to text if not present
                if action_data.get("locator") not in ["title", "text"]:
                    action_data["locator"] = "title"
                    action_data["value"] = action_data.get("value", "Send") or "Send"
                action_data["description"] = action_data.get("description", "Click Send button by title")
                action_data["confidence"] = max(float(action_data.get("confidence", 0)), 0.85)
            
            # Return mapped action (keep LLM-chosen locator/value as-is)
            # --- Store result in both caches ---
            try:
                cache_key = self._build_action_cache_key(step, page_context)
                step_key = self._normalize_step(step)

                # Limit action cache to 500 entries (drop oldest)
                if len(self._action_cache) >= 500:
                    oldest_key = next(iter(self._action_cache))
                    del self._action_cache[oldest_key]
                self._action_cache[cache_key] = action_data

                # Limit step cache to 200 entries (drop oldest)
                if step_key:
                    if len(self._step_cache) >= 200:
                        oldest_key = next(iter(self._step_cache))
                        del self._step_cache[oldest_key]
                    self._step_cache[step_key] = action_data

                # Periodically log cache stats every 5 LLM requests
                if self.llm_request_count % 5 == 0:
                    print(
                        f"[CACHE] Stats — LLM: {self.llm_request_count} | "
                        f"Hits: {self.cache_hit_count} | "
                        f"Action entries: {len(self._action_cache)} | "
                        f"Step entries: {len(self._step_cache)}"
                    )
            except Exception as store_err:
                print(f"[CACHE] Failed to store action in cache: {store_err}")

            return action_data
                
        except Exception as e:
            print(f"[Error] LLM action mapping failed: {e}")
            # Fallback to basic text matching
            return self._fallback_action_mapping(step, page_context)

    def _fallback_action_mapping(self, step: str, page_context: Dict[str, Any]) -> Dict[str, Any]:
        """Fallback action mapping when LLM fails."""
        step_lower = step.lower()
        
        # Keyboard press heuristics (generic): parse patterns like "press Ctrl+S", "press Tab 3 times"
        m = re.search(r"press\s+([a-zA-Z+]+)(?:\s+(\d+)\s*(?:x|times)?)?", step_lower)
        if m:
            raw_key = m.group(1)
            count = int(m.group(2)) if m.group(2) else 1
            # Normalize common key names
            key_map = {
                "ctrl": "Control",
                "control": "Control",
                "shift": "Shift",
                "alt": "Alt",
                "enter": "Enter",
                "tab": "Tab",
                "esc": "Escape",
                "escape": "Escape",
                "space": "Space",
                "backspace": "Backspace",
                "delete": "Delete",
                "home": "Home",
                "end": "End",
                "pageup": "PageUp",
                "pagedown": "PageDown",
            }
            # Support chords like ctrl+enter
            parts = [p.strip() for p in raw_key.split("+") if p.strip()]
            normalized_parts = [key_map.get(p, p.capitalize()) for p in parts]
            normalized_key = "+".join(normalized_parts)
            return {
                "action": "press",
                "locator": "keyboard",
                "value": normalized_key,
                "count": count,
                "description": f"Press {normalized_key}{' x'+str(count) if count>1 else ''}",
                "confidence": 0.85,
                "reasoning": "Fallback: generic keyboard press request"
            }

        if any(keyword in step_lower for keyword in ["copilot", "message copilot", "ask copilot"]):
            return {
                "action": "click",
                "locator": "iframe_id",
                "value": "cacheable-iframe:b5abf2ae-c16b-4310-8f8a-d3bcdb52f162",
                "description": "Interact with Copilot app in iframe",
                "confidence": 0.8,
                "reasoning": "Fallback: Copilot-related action detected, targeting Copilot iframe"
            }
        elif "send" in step_lower:
            return {
                "action": "click",
                "locator": "title",
                "value": "Send (Ctrl+Enter)",
                "description": "Click send button by title",
                "confidence": 0.8,
                "reasoning": "Fallback: Send action detected - using specific title attribute"
            }

    async def execute_action(self, page: Page, action: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the mapped action and return results."""
        result = {
            "success": False,
            "action": action,
            "timestamp": datetime.now().isoformat(),
            "error": None,
            "details": {}
        }
        
        try:
            locator = action["locator"]
            value = action["value"]
            action_type = action["action"]
            input_text = action.get("input_text", "")

            # PRIORITY: Fast-path for "Update" button with data-telemetry-id="PublishAgentButton.Button"
            if action_type == "click" and isinstance(value, str) and value.strip().lower() == "update":
                print(f"[DEBUG] PRIORITY: Fast-path for Update button with data-telemetry-id")
                try:
                    el = None
                    found_in_frame = None
                    
                    # Direct selector for the Update button using data-telemetry-id
                    update_selector = '[data-telemetry-id="PublishAgentButton.Button"]'
                    
                    # Try main page first (fastest)
                    print(f"[DEBUG] Searching main page for Update button...")
                    el = await page.query_selector(update_selector)
                    if el:
                        found_in_frame = "main"
                        print(f"[DEBUG] Found Update button in main page")
                    
                    # If not in main, search iframes quickly
                    if not el:
                        print(f"[DEBUG] Not found in main page, searching iframes...")
                        frames = self._collect_all_frames(page)
                        print(f"[DEBUG] Searching {len(frames)} frames for Update button")
                        
                        for frame in frames:
                            try:
                                frame_el = await frame.query_selector(update_selector)
                                if frame_el:
                                    el = frame_el
                                    found_in_frame = frame.url or "iframe"
                                    print(f"[DEBUG] Found Update button in frame: {found_in_frame}")
                                    break
                            except Exception:
                                continue
                    
                    if el and found_in_frame:
                        # Click with minimal wait
                        try:
                            await el.scroll_into_view_if_needed()
                        except Exception:
                            pass
                        
                        await page.wait_for_timeout(50)  # Minimal wait for rendering
                        
                        try:
                            await el.click(timeout=5000)
                            result["success"] = True
                            result["details"]["action_performed"] = "click"
                            result["details"]["frame"] = found_in_frame
                            result["details"]["element_info"] = {
                                "tag": await el.evaluate("el => el.tagName"),
                                "text": await el.text_content(),
                                "data-telemetry-id": await el.get_attribute("data-telemetry-id")
                            }
                            print(f"[SUCCESS] Clicked Update button successfully in {found_in_frame}")
                            return result
                        except Exception as click_err:
                            print(f"[DEBUG] Update button click failed: {click_err}")
                    else:
                        print(f"[DEBUG] Update button not found with data-telemetry-id selector, will try other methods")
                except Exception as e:
                    print(f"[DEBUG] Fast-path Update button search failed: {e}, will try other methods")

            # Special handling for wait action - no element needed
            if action_type == "wait":
                import re
                description = action.get("description", "")
                # Parse duration from description, e.g., "Wait for 5 seconds."
                duration_match = re.search(r"wait\s+for\s+(\d+)\s+seconds?", description, re.IGNORECASE)
                if duration_match:
                    duration = int(duration_match.group(1))
                else:
                    duration = 5  # default
                
                print(f"[DEBUG] Waiting for {duration} seconds")
                await page.wait_for_timeout(duration * 1000)
                result["success"] = True
                result["details"]["action_performed"] = "wait"
                result["details"]["duration"] = duration
                return result

            # Special handling for verify_ocr action - OCR-based text verification
            if action_type == "verify_ocr":
                target_text = value
                print(f"[DEBUG] Performing OCR verification for text: '{target_text}'")
                try:
                    # Ensure page is ready before taking screenshot
                    await self._wait_for_page_ready(page, timeout_seconds=15)
                    
                    # Use a lightweight page-ready wait instead of a fixed sleep
                    await page.wait_for_selector('body', timeout=1000)
                    
                    # Call the OCR verification function
                    ocr_result = await verify_text_on_screen(
                        page=page,
                        target_text=target_text,
                        client=self.client,
                        model=None  # Use default vision model
                    )
                    
                    print(f"[DEBUG] OCR raw response: '{ocr_result.get('raw_response', 'N/A')}'")
                    print(f"[DEBUG] OCR model used: {ocr_result.get('model', 'N/A')}")
                    print(f"[DEBUG] OCR error: {ocr_result.get('error', 'None')}")
                    
                    result["details"]["ocr_result"] = ocr_result
                    result["details"]["target_text"] = target_text
                    
                    if ocr_result["found"]:
                        result["success"] = True
                        result["details"]["action_performed"] = "verify_ocr"
                        print(f"[SUCCESS] OCR verification found text: '{target_text}'")
                    else:
                        # Save screenshot for debugging on failure
                        try:
                            screenshot_path = f"screenshot_debug_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                            await page.screenshot(path=screenshot_path, full_page=True)
                            print(f"[DEBUG] Saved debug screenshot to: {screenshot_path}")
                            result["details"]["debug_screenshot"] = screenshot_path
                        except Exception as e:
                            print(f"[DEBUG] Failed to save debug screenshot: {e}")
                        
                        result["error"] = f"OCR verification failed: text '{target_text}' not found on screen"
                        print(f"[FAILED] OCR verification: text '{target_text}' not found")
                        
                except Exception as e:
                    result["error"] = f"OCR verification error: {e}"
                    print(f"[ERROR] OCR verification failed: {e}")
                
                return result

            # New contract: optional frame scoping based on frame_path
            frame_path = action.get("frame_path")
            search_frame: Page = page
            element_found = None
            
            if frame_path:
                try:
                    sf = await get_iframe_frame_by_path(page, frame_path)
                    if sf:
                        search_frame = sf
                        print(f"[DEBUG] Using frame_path for element search: {frame_path}")
                    else:
                        print(f"[DEBUG] Could not resolve frame_path '{frame_path}', will search all frames")
                        frame_path = None  # Reset to trigger multi-frame search
                except Exception as e:
                    print(f"[DEBUG] Resolving frame_path '{frame_path}' failed: {e}, will search all frames")
                    frame_path = None  # Reset to trigger multi-frame search

            # Scroll-by-text is special: in virtualized lists the target text often isn't in the DOM yet,
            # so trying to "find element then scroll" fails. Instead, actively scroll until the text becomes
            # visible in the viewport.
            if action_type == "scroll" and locator == "text" and isinstance(value, str):
                try:
                    scroll_target = value.strip()
                    if scroll_target:
                        ok = await self._scroll_to_text_in_frame(search_frame, scroll_target)
                        if ok:
                            result["success"] = True
                            result["details"]["action_performed"] = "scroll"
                            result["details"]["frame"] = frame_path or "main"
                            result["details"]["scroll_target"] = scroll_target
                            return result
                except Exception as e:
                    print(f"[DEBUG] Scroll-by-text fast path failed: {e}")
            
            # Scroll page-level: if action is scroll with locator="page" or empty value, scroll the entire frame
            if action_type == "scroll" and (locator == "page" or not (value and str(value).strip())):
                try:
                    print(f"[DEBUG] Scroll page-level action detected. Scrolling frame...")
                    # Scroll down the entire page
                    await search_frame.evaluate("() => window.scrollBy(0, 500)")
                    await search_frame.wait_for_timeout(300)
                    result["success"] = True
                    result["details"]["action_performed"] = "scroll"
                    result["details"]["frame"] = frame_path or "main"
                    result["details"]["scroll_direction"] = "down"
                    result["details"]["scroll_distance"] = 500
                    return result
                except Exception as e:
                    result["error"] = f"Page-level scroll failed: {e}"
                    print(f"[DEBUG] Page-level scroll failed: {e}")
                    return result

            # Contextual "Share" click: if the step says Share for a specific agent name,
            # click the Share button in that agent's row/card (not the first Share on the page).
            if action_type == "click" and isinstance(value, str) and isinstance(locator, str):
                try:
                    step_text = (action.get("step") or action.get("description") or "").strip()
                    if step_text:
                        import re
                        # Accept formats like:
                        # - Click on "Share" button for DAWithoutCapability
                        # - Click on "Share" button for "DAWithoutCapability"
                        m = re.search(r"\bshare\b.*?\bfor\b\s+[\"“']?(.+?)[\"”']?\s*$", step_text, re.IGNORECASE)
                        if m and (value.lower().strip() == "share" or "share" in value.lower()):
                            agent_name = m.group(1).strip()
                            if agent_name:
                                ok = await self._click_share_for_agent_in_frame(search_frame, agent_name)
                                if ok:
                                    result["success"] = True
                                    result["details"]["action_performed"] = "click"
                                    result["details"]["frame"] = frame_path or "main"
                                    result["details"]["scoped"] = True
                                    result["details"]["scoped_target"] = {"agent_name": agent_name, "button": "Share"}
                                else:
                                    result["success"] = False
                                    result["error"] = f"Could not find Share button for agent '{agent_name}'"
                                    result["details"]["frame"] = frame_path or "main"
                                    result["details"]["scoped"] = True
                                    result["details"]["scoped_target"] = {"agent_name": agent_name, "button": "Share"}
                                return result
                except Exception as e:
                    print(f"[DEBUG] Scoped Share click fast path failed: {e}")

            # Contextual "More" click: if the step says "More" / "..." for a specific agent name,
            # click the More button in that agent's row/card only (not the first More on the page).
            if action_type == "click" and isinstance(value, str) and isinstance(locator, str):
                try:
                    step_text = (action.get("step") or action.get("description") or "").strip()
                    value_lower = value.lower().strip()
                    is_more = value_lower in ("more", "...", "\u22ef", "\u2026") or "more" in value_lower
                    if step_text and is_more:
                        import re as _re
                        # Accept formats like:
                        # - Click on "More" button for AgentWithoutCapability
                        # - Click More for "AgentWithoutCapability"
                        # - Click "..." for AgentWithGA
                        m = _re.search(r'\b(?:more|\.\.\.)\b.*?\bfor\b\s+["\u201c\u2018]?(.+?)["\u201d\u2019]?\s*$', step_text, _re.IGNORECASE)
                        if m:
                            agent_name = m.group(1).strip()
                            if agent_name:
                                print(f"[DEBUG] Scoped More click: agent='{agent_name}'")
                                ok = await self._click_more_for_agent_in_frame(page, agent_name)
                                if ok:
                                    result["success"] = True
                                    result["details"]["action_performed"] = "click"
                                    result["details"]["scoped"] = True
                                    result["details"]["scoped_target"] = {"agent_name": agent_name, "button": "More"}
                                else:
                                    result["success"] = False
                                    result["error"] = f"Could not find More button for agent '{agent_name}'"
                                    result["details"]["scoped"] = True
                                    result["details"]["scoped_target"] = {"agent_name": agent_name, "button": "More"}
                                return result
                except Exception as e:
                    print(f"[DEBUG] Scoped More click fast path failed: {e}")

            # FAST-PATH: Click on "Apply" button in modal dialogs
            if locator == "text" and isinstance(value, str) and "apply" in value.lower():
                print(f"[DEBUG] Fast-path: Looking for 'Apply' button in modal dialogs")
                try:
                    el = None
                    # First, search for modal dialogs
                    dialog_selectors = [
                        "[role='dialog']",
                        "[aria-modal='true']",
                        ".fui-DialogSurface",
                        "[data-tabster*='modalizer']"
                    ]
                    
                    for dlg_sel in dialog_selectors:
                        try:
                            dialogs = await page.query_selector_all(dlg_sel)
                            print(f"[DEBUG] Found {len(dialogs)} dialog(s) with selector: {dlg_sel}")
                            
                            for dialog in dialogs:
                                try:
                                    # Check if dialog is visible
                                    bbox = await dialog.bounding_box()
                                    if bbox and bbox["width"] > 0 and bbox["height"] > 0:
                                        # Search for Apply button inside this dialog
                                        apply_button = await dialog.query_selector("button:has-text('Apply')")
                                        if not apply_button:
                                            apply_button = await dialog.query_selector("[role='button']:has-text('Apply')")
                                        if not apply_button:
                                            apply_button = await dialog.query_selector("button:text('Apply')")
                                        if not apply_button:
                                            # Try exact text match
                                            buttons = await dialog.query_selector_all("button")
                                            for btn in buttons:
                                                btn_text = await btn.text_content()
                                                if btn_text and "Apply" in btn_text:
                                                    apply_button = btn
                                                    break
                                        
                                        if apply_button:
                                            print(f"[DEBUG] Found Apply button in dialog")
                                            el = apply_button
                                            break
                                except Exception as d_err:
                                    continue
                            
                            if el:
                                break
                        except Exception:
                            continue
                    
                    if el:
                        # Click the button
                        try:
                            await el.scroll_into_view_if_needed()
                            await page.wait_for_timeout(50)
                            await el.click()
                            result["success"] = True
                            result["details"]["action_performed"] = "click"
                            result["details"]["frame"] = "dialog"
                            result["details"]["element_info"] = {
                                "tag": await el.evaluate("el => el.tagName"),
                                "text": await el.text_content()
                            }
                            print(f"[SUCCESS] Clicked Apply button in modal dialog")
                            return result
                        except Exception as click_err:
                            print(f"[DEBUG] Apply button click failed: {click_err}")
                    else:
                        print(f"[DEBUG] Apply button not found in any visible dialog")
                except Exception as dialog_err:
                    print(f"[DEBUG] Dialog search for Apply button failed: {dialog_err}")
            
            # STRICT: XPath with data-telemetry-id - execute immediately with verification, search all frames
            if locator == "xpath" and value and "data-telemetry-id" in value:
                print(f"[DEBUG] Strict XPath for data-telemetry-id: {value}")
                try:
                    el = None
                    found_in_frame = None
                    
                    # First, try main page
                    print(f"[DEBUG] Searching in main page...")
                    els = await page.query_selector_all(f"xpath={value}")
                    if els and len(els) > 0:
                        el = els[0]
                        found_in_frame = page.main_frame
                        print(f"[DEBUG] Found element in main page ({len(els)} matches)")
                    
                    # If not found in main page, search in all iframes
                    if not el:
                        print(f"[DEBUG] Not found in main page, searching in all iframes...")
                        frames = self._collect_all_frames(page)
                        print(f"[DEBUG] Collected {len(frames)} frames to search")
                        
                        for frame in frames:
                            try:
                                frame_els = await frame.query_selector_all(f"xpath={value}")
                                if frame_els and len(frame_els) > 0:
                                    el = frame_els[0]
                                    found_in_frame = frame
                                    print(f"[DEBUG] Found element in frame (URL: {frame.url}) ({len(frame_els)} matches)")
                                    break
                            except Exception as frame_err:
                                # Frame might be cross-origin or no longer attached
                                continue
                    
                    if not el or not found_in_frame:
                        result["error"] = f"Element not found in any frame for strict XPath: {value}"
                        print(f"[ERROR] No element found matching XPath in main page or any iframe: {value}")
                        return result
                    
                    # Verify element is visible and enabled
                    try:
                        if not await el.is_visible():
                            result["error"] = f"Element not visible for XPath: {value}"
                            print(f"[ERROR] Element not visible")
                            return result
                    except Exception as vis_err:
                        print(f"[DEBUG] Could not check visibility: {vis_err}, proceeding anyway")
                    
                    try:
                        if not await el.is_enabled():
                            result["error"] = f"Element not enabled for XPath: {value}"
                            print(f"[ERROR] Element not enabled")
                            return result
                    except Exception as en_err:
                        print(f"[DEBUG] Could not check enabled state: {en_err}, proceeding anyway")
                    
                    # Scroll into view and click
                    try:
                        await el.scroll_into_view_if_needed()
                    except Exception:
                        pass
                    await page.wait_for_timeout(100)
                    
                    try:
                        await el.click()
                        result["success"] = True
                        result["details"]["action_performed"] = "click"
                        result["details"]["frame"] = found_in_frame.url or "iframe"
                        result["details"]["element_info"] = {
                            "tag": await el.evaluate("el => el.tagName"),
                            "text": await el.text_content(),
                            "data-telemetry-id": await el.get_attribute("data-telemetry-id")
                        }
                        print(f"[SUCCESS] Successfully clicked element via strict XPath")
                        return result
                    except Exception as click_err:
                        print(f"[ERROR] Click failed: {click_err}")
                        result["error"] = f"Click failed for XPath: {click_err}"
                        return result
                except Exception as e:
                    result["error"] = f"Strict XPath execution failed: {e}"
                    print(f"[ERROR] Strict XPath handler failed: {e}")
                    return result
            
            # Fast-path: if LLM returned a concrete locator/value (+ optional frame_path), resolve directly
            simple_locators = {"data-testid", "aria-label", "placeholder", "id", "text", "data-telemetry-id"}
            if locator in simple_locators:
                if frame_path:
                    # When a specific frame_path is provided, try the deepest descendant frames first
                    try:
                        sf = await get_iframe_frame_by_path(page, frame_path)
                        if sf:
                            frames_to_try = self._get_descendant_frames_deep_first(sf)
                            print(f"[DEBUG] Searching for element '{value}' in frame_path and descendants (deepest-first): {frame_path}")

                            el = None
                            for f in frames_to_try:
                                try:
                                    if locator == "data-testid":
                                        el = await f.query_selector(f"[data-testid='{value}']")
                                    elif locator == "data-telemetry-id":
                                        el = await f.query_selector(f"[data-telemetry-id='{value}']")
                                    elif locator == "aria-label":
                                        try:
                                            el = await f.query_selector(f"[aria-label='{value}']")
                                        except Exception:
                                            el = None

                                        if not el:
                                            try:
                                                candidates = await f.query_selector_all(f"[aria-label*=\"{value}\"]")
                                            except Exception:
                                                candidates = []

                                            preferred = None
                                            for cand in candidates:
                                                try:
                                                    tag = (await cand.evaluate("el => el.tagName.toLowerCase()")) or ""
                                                    role = (await cand.get_attribute("role")) or ""
                                                    if tag == "button" or role == "button":
                                                        preferred = cand
                                                        break
                                                except Exception:
                                                    continue

                                            if preferred:
                                                el = preferred
                                            elif candidates:
                                                el = candidates[0]
                                    elif locator == "placeholder":
                                        try:
                                            el = await f.get_by_placeholder(value).element_handle()
                                        except Exception:
                                            el = None
                                        if not el:
                                            try:
                                                el = await f.get_by_label(value, exact=False).element_handle()
                                            except Exception:
                                                el = None
                                        if not el:
                                            try:
                                                el = await f.query_selector(f"[role='combobox'][aria-label*=\"{value}\"]")
                                                if not el:
                                                    el = await f.query_selector(f"[contenteditable='true'][aria-label*=\"{value}\"]")
                                            except Exception:
                                                el = None
                                    elif locator == "id":
                                        el = await f.query_selector(f"#{value}")
                                    elif locator == "text":
                                        try:
                                            el = await f.query_selector(f"//*[contains(text(), '{value}')]")
                                        except Exception:
                                            el = None

                                except Exception:
                                    el = None

                                if el:
                                    # Compute a stable frame path for the found frame
                                    try:
                                        fp = self._compute_frame_path(f)
                                    except Exception:
                                        fp = frame_path

                                    element_found = {'element': el, 'frame_path': fp, 'frame': f}
                                    break
                        else:
                            print(f"[DEBUG] Could not resolve frame_path '{frame_path}', will search all frames")
                            frame_path = None  # Fall through to global search
                    except Exception as e:
                        print(f"[DEBUG] Error resolving frame_path '{frame_path}' for descendant search: {e}")
                        frame_path = None
                else:
                    # No frame_path specified or it failed: restrict search to the current active page/frame only.
                    print(f"[DEBUG] Searching only in the active container/frame for element '{value}'")
                    element_found = await self._find_element_in_active_frame(search_frame, locator, value)
                
                # If element was found, perform the action
                if element_found:
                    el = element_found['element']
                    found_frame_path = element_found['frame_path']
                    
                    if action_type == "click":
                        clicked = await self._robust_click(el, page=page, frame=element_found.get('frame'))
                        if clicked:
                            result["success"] = True
                            result["details"]["action_performed"] = "click"
                            result["details"]["frame"] = found_frame_path
                            print(f"[SUCCESS] Direct click via locator {locator}='{value}' in frame {found_frame_path}")
                            return result
                        else:
                            result["error"] = "Click failed after fallbacks"
                            return result
                    elif action_type == "type":
                        await el.fill(input_text)
                        result["success"] = True
                        result["details"]["action_performed"] = "type"
                        result["details"]["input_text"] = input_text
                        result["details"]["frame"] = found_frame_path
                        print(f"[SUCCESS] Direct type via locator {locator}='{value}' in frame {found_frame_path}")
                        return result
                    # other actions fall through to legacy logic

            # Handle iframe-based actions from older contract (still supported for backward compatibility)
            if locator in ["iframe_id", "iframe_path"]:
                try:
                    print(f"[DEBUG] Attempting iframe-based action on iframe locator '{locator}': {value}")
                    
                    # First check if page is still valid
                    try:
                        await page.evaluate("() => document.body.offsetHeight")
                    except Exception as e:
                        result["error"] = f"Page is no longer valid: {e}"
                        return result
                    
                    iframe_frame = None
                    iframe_identifier = value

                    if locator == "iframe_path":
                        iframe_frame = await get_iframe_frame_by_path(page, iframe_identifier)
                        if not iframe_frame:
                            result["error"] = f"Iframe content not accessible for path '{iframe_identifier}' (likely cross-origin iframes cannot be automated)"
                            return result
                    else:
                        # locator == iframe_id
                        iframe_element = None
                        try:
                            iframe_element = await page.query_selector(f"iframe#{value}")
                        except Exception:
                            iframe_element = await page.query_selector(f"iframe[id='{value}']")

                        if not iframe_element:
                            try:
                                iframe_element = await page.query_selector(f"iframe[data-appid*='{value.split(':')[-1][:8]}']")
                            except Exception:
                                pass

                            # If not found in main page, search inside modal dialogs
                            if not iframe_element:
                                print(f"[DEBUG] Iframe '{value}' not found in main page, searching in modal dialogs")
                                modal_selectors = [
                                    "[aria-modal='true']",
                                    "[role='dialog']",
                                    "[data-testid*='dialog']",
                                    ".fui-DialogSurface",
                                    "[data-tabster*='modalizer']",
                                    "[class*='modal']",
                                    "[class*='dialog']",
                                    "[id*='modal']",
                                    "[id*='dialog']"
                                ]

                            for modal_selector in modal_selectors:
                                try:
                                    modals = await page.query_selector_all(modal_selector)
                                    for modal in modals:
                                        try:
                                            iframe_element = await modal.query_selector(f"iframe#{value}")
                                            if not iframe_element:
                                                iframe_element = await modal.query_selector(f"iframe[id='{value}']")
                                            if iframe_element:
                                                print(f"[DEBUG] Found iframe '{value}' inside modal with selector: {modal_selector}")
                                                break
                                        except Exception:
                                            continue
                                    if iframe_element:
                                        break
                                except Exception:
                                    continue
                            
                            if not iframe_element:
                                result["error"] = f"Iframe with ID '{value}' not found"
                                return result
                        
                        iframe_frame = await iframe_element.content_frame()
                        if not iframe_frame:
                            # Check if it's cross-origin
                            src = await iframe_element.get_attribute("src") or ""
                            if src and (src.startswith("https://") or src.startswith("http://")):
                                result["error"] = f"Iframe content not accessible (likely cross-origin) for '{value}'. Cross-origin iframes cannot be automated due to browser security restrictions."
                            else:
                                result["error"] = f"Iframe content not accessible for '{value}'"
                            return result
                    
                    print(f"[DEBUG] Successfully accessed iframe content: {iframe_frame.url}")
                    # Ensure iframe content is fully loaded before searching
                    try:
                        await iframe_frame.wait_for_load_state("domcontentloaded", timeout=8000)
                    except Exception:
                        pass
                    
                    desc_for_search = action.get("description", action.get("value", ""))

                    # 1) Deterministic Copilot Studio field targeting (name/description/instructions)
                    try:
                        copilot_hit = await self._try_copilot_studio_targets(
                            iframe_frame,
                            action_type,
                            desc_for_search,
                            input_text,
                            result
                        )
                        if copilot_hit:
                            return result
                    except Exception as e:
                        print(f"[DEBUG] Copilot targeted fallback failed: {e}")

                    # 2) Toggle handling (Search all websites ON/OFF)
                    try:
                        desc_lower = desc_for_search.lower()
                        if "ensure the toggle for" in desc_lower and (" on" in desc_lower or " off" in desc_lower):
                            label = self._extract_quoted(desc_for_search) or desc_for_search
                            desired_on = " on" in desc_lower
                            if await self._ensure_toggle_state_in_frame(iframe_frame, label, desired_on):
                                result["success"] = True
                                result["details"]["action_performed"] = "toggle"
                                result["details"]["frame"] = "iframe:toggle"
                            return result
                    except Exception as e:
                        print(f"[DEBUG] Toggle handling failed: {e}")

                    # 3) Scroll handling inside iframe
                    if action_type == "scroll":
                        target = self._extract_quoted(desc_for_search)
                        if target:
                            if await self._scroll_to_text_in_frame(iframe_frame, target):
                                result["success"] = True
                                result["details"]["action_performed"] = "scroll"
                                result["details"]["frame"] = "iframe:scroll"
                                return result

                    # 4) LLM-guided iframe element selection using full element list from iframe
                    target_element_locator = None
                    try:
                        print(f"[DEBUG] Trying LLM-guided iframe element selection for: {desc_for_search}")
                        success = await self._handle_iframe_click_with_llm_guidance(
                            iframe_frame,
                            iframe_identifier,
                            action,
                            result
                        )
                        if success:
                            return result
                    except Exception as e:
                        print(f"[DEBUG] LLM-guided iframe element selection failed: {e}")
                    
                    # 5) Fallback: recursive search by description in this iframe and any nested iframes
                    target_element_locator = await find_element_in_frame_recursive(
                        iframe_frame,
                        action_type,
                        desc_for_search,
                        input_text,
                    )
                    if not target_element_locator:
                        # If content looks tiny, wait and retry once
                        try:
                            content_len = len(await iframe_frame.content())
                        except Exception:
                            content_len = 0
                        if content_len < 2000:
                            print(f"[DEBUG] Iframe content small ({content_len} chars), waiting 2s and retrying element search")
                            await iframe_frame.wait_for_timeout(500)
                            target_element_locator = await self._find_element_in_frame_recursive(
                                iframe_frame,
                                action_type,
                                desc_for_search,
                                input_text
                            )
                    # 4) As a last resort, if still not found, attempt a main-page search (fallback)
                    if not target_element_locator:
                        try:
                            print(f"[DEBUG] Fallback: searching in main page for description: {desc_for_search}")
                            target_element_locator = await self._find_element_in_frame(
                                page,
                                action_type,
                                desc_for_search,
                                input_text
                            )
                        except Exception:
                            pass

                    if not target_element_locator:
                        result["error"] = f"Could not find target element in iframe '{value}' for description: {action.get('description', action.get('value', ''))}"
                        return result
                        
                    if action_type == "click":
                        clicked = await self._robust_click(target_element_locator, frame=iframe_frame)
                        if clicked:
                            result["success"] = True
                            result["details"]["action_performed"] = "click"
                            result["details"]["frame"] = f"iframe:{value}"
                            print(f"[SUCCESS] Clicked element in iframe {value}")
                            return result
                        else:
                            result["error"] = "Click failed after fallbacks"
                            return result
                    
                    elif action_type == "type":
                        await target_element_locator.fill(input_text)
                        result["success"] = True
                        result["details"]["action_performed"] = "type"
                        result["details"]["input_text"] = input_text
                        result["details"]["frame"] = f"iframe:{value}"
                        print(f"[SUCCESS] Typed text in iframe {value}")
                        return result
                    
                    elif action_type == "scroll":
                        # Handle scroll action as a wait/refresh action
                        try:
                            await iframe_frame.wait_for_timeout(3000)  # Wait 3 seconds
                            result["success"] = True
                            result["details"]["action_performed"] = "wait"
                            result["details"]["frame"] = f"iframe:{value}"
                            result["details"]["wait_duration"] = "10 seconds"
                            print(f"[SUCCESS] Waited 10 seconds in iframe {value}")
                            return result
                        except Exception as e:
                            result["error"] = f"Wait action failed in iframe: {e}"
                            return result
                    else:
                        result["error"] = f"Action type '{action_type}' not supported for iframe operations"
                        return result
                        
                except Exception as e:
                    result["error"] = f"Iframe action failed: {e}"
                    return result
            
            # Normalize: if LLM returned text for a known aria-label CTA, upgrade to aria-label
            try:
                if action_type == "click" and locator == "text" and isinstance(value, str) and "create a new event" in value.lower():
                    locator = "aria-label"
                    # Keep the exact value; aria fast-path will try period/no-period variants
                    print("[DEBUG] Upgrading locator from text to aria-label for 'Create a new event'")
            except Exception:
                pass
            
            # Helper: generate normalization variants for matching values
            def _value_variants(v: str) -> list[str]:
                variants = {str(v).strip()}
                # toggle trailing period
                if v.endswith("."):
                    variants.add(v.rstrip("."))
                else:
                    variants.add(v + ".")
                return list(variants)

            # Helper: try to find element in iframe content
            async def _find_in_iframe_content(iframe_id: str, loc: str, raw_value: str):
                """Find element within specific iframe content."""
                try:
                    # Get the iframe element - handle IDs with special characters
                    iframe_element = None
                    try:
                        iframe_element = await page.query_selector(f"iframe#{iframe_id}")
                    except Exception:
                        iframe_element = await page.query_selector(f"iframe[id='{iframe_id}']")
                    
                    if not iframe_element:
                        return None
                    
                    # Get the iframe's content frame
                    iframe_frame = await iframe_element.content_frame()
                    if not iframe_frame:
                        return None
                    
                    # Now search within the iframe content
                    variant_list = [raw_value] if loc == "xpath" else _value_variants(raw_value)
                    for vv in variant_list:
                        try:
                            if loc == "aria-label":
                                el = await iframe_frame.query_selector(f"[aria-label='{vv}']")
                                if not el:
                                    el = await iframe_frame.query_selector(f"button[aria-label='{vv}']")
                                if not el:
                                    el = await iframe_frame.query_selector(f"[role='button'][aria-label='{vv}']")
                            elif loc == "text":
                                el = await iframe_frame.query_selector(f"button:has-text('{vv}')")
                                if not el:
                                    el = await iframe_frame.query_selector(f"[role='button']:has-text('{vv}')")
                                if not el:
                                    el = await iframe_frame.query_selector(f":has-text('{vv}')")
                            elif loc == "placeholder":
                                el = await iframe_frame.query_selector(f"[placeholder='{vv}']")
                            elif loc == "title":
                                el = await iframe_frame.query_selector(f"[title='{vv}']")
                            elif loc == "id":
                                el = await iframe_frame.query_selector(f"#{vv}")
                            elif loc == "name":
                                el = await iframe_frame.query_selector(f"[name='{vv}']")
                            elif loc == "data-testid":
                                el = await iframe_frame.query_selector(f"[data-testid='{vv}']")
                            elif loc == "data-telemetry-id":
                                el = await iframe_frame.query_selector(f"[data-telemetry-id='{vv}']")
                            elif loc == "xpath":
                                try:
                                    el = await iframe_frame.query_selector(f"xpath={raw_value}")
                                except Exception:
                                    el = None
                            else:
                                el = None
                            
                            if el:
                                return el, iframe_frame, iframe_element
                        except Exception:
                            continue
                    return None
                except Exception as e:
                    print(f"[DEBUG] Error finding element in iframe {iframe_id}: {e}")
                    return None

            # Helper: try to find element in a frame with value variants
            async def _find_in_frame(f, loc: str, raw_value: str):
                # For XPath, do not produce variants; run exactly once with the raw expression
                variant_list = [raw_value] if loc == "xpath" else _value_variants(raw_value)
                for vv in variant_list:
                    try:
                        if loc == "app_store_item":
                            # Search Teams app store item cards
                            candidates = []
                            try:
                                candidates = await f.query_selector_all("[data-testid^='store-item'], [data-inp='store-item'], [role='option'][data-testid^='store-item']")
                            except Exception:
                                candidates = []
                            # Pick the first visible card whose text includes the app name
                            for cand in candidates:
                                try:
                                    text = (await cand.inner_text()) or ""
                                    if vv.strip().lower() in text.lower():
                                        bb = await cand.bounding_box()
                                        if bb and bb.get("width", 0) > 0 and bb.get("height", 0) > 0:
                                            return cand
                                except Exception:
                                    continue
                            # Fallback to any button/listitem containing the app name
                            try:
                                el = await f.query_selector(f"button:has-text('{vv}')")
                                if el:
                                    return el
                            except Exception:
                                pass
                            try:
                                el = await f.query_selector(f"[role='option']:has-text('{vv}')")
                                if el:
                                    return el
                            except Exception:
                                pass

                            # Final fallback: try text-based search with same value
                            try:
                                el = await f.query_selector(f"button:has-text('{vv}')")
                                if not el:
                                    el = await f.query_selector(f"[role='button']:has-text('{vv}')")
                                if not el:
                                    el = await f.query_selector(f":text-is('{vv}')")
                                if not el:
                                    el = await f.query_selector(f":has-text('{vv}')")
                                if el:
                                    return el
                            except Exception:
                                pass

                            return None
                        if loc == "app_store_item_index":
                            # Return the first/ith visible store item card
                            try:
                                idx = int(raw_value)
                            except Exception:
                                idx = 0
                            try:
                                cards = await f.query_selector_all("[data-testid^='store-item'], [data-inp='store-item'], [role='option'][data-testid^='store-item']")
                            except Exception:
                                cards = []
                            visible_cards = []
                            for cand in cards:
                                try:
                                    bb = await cand.bounding_box()
                                    if bb and bb.get('width',0) > 0 and bb.get('height',0) > 0:
                                        visible_cards.append(cand)
                                except Exception:
                                    continue
                            if idx < len(visible_cards):
                                return visible_cards[idx]
                            return None
                        if loc == "aria-label":
                            # DEBUG: Show all elements with similar aria-labels
                            try:
                                all_aria_labels = await f.query_selector_all(f"[aria-label*='{raw_value.split()[0]}']")
                                print(f"[DEBUG] Found {len(all_aria_labels)} elements with aria-label containing '{raw_value.split()[0]}':")
                                for i, elem in enumerate(all_aria_labels[:5]):  # Show first 5
                                    try:
                                        tag = await elem.evaluate("el => el.tagName.toLowerCase()")
                                        aria = await elem.get_attribute("aria-label")
                                        text = await elem.text_content()
                                        print(f"  [{i}] <{tag}> aria-label='{aria}' text='{text}'")
                                    except:
                                        pass
                            except Exception as e:
                                print(f"[DEBUG] Couldn't search for similar aria-labels: {e}")
                            
                            # Prefer exact aria-label matches and pick a visible one
                            candidates = []
                            try:
                                el = await f.query_selector(f"[aria-label='{vv}']")
                                if el:
                                    candidates.append(el)
                            except Exception:
                                pass
                            try:
                                el = await f.query_selector(f"button[aria-label='{vv}']")
                                if el:
                                    candidates.append(el)
                            except Exception:
                                pass
                            try:
                                el = await f.query_selector(f"[role='button'][aria-label='{vv}']")
                                if el:
                                    candidates.append(el)
                            except Exception:
                                pass
                            # Fallback to Playwright's label locator in case of fast DOM churn
                            try:
                                locator_by_label = f.get_by_label(vv, exact=True)
                                handle = await locator_by_label.element_handle()
                                if handle:
                                    candidates.append(handle)
                            except Exception:
                                pass

                            # Choose the first visible candidate
                            preferred: list[Any] = []
                            others: list[Any] = []
                            for cand in candidates:
                                try:
                                    tag = (await cand.evaluate("el => (el.tagName||'').toLowerCase()")) or ""
                                except Exception:
                                    tag = ""
                                try:
                                    role_attr = await cand.get_attribute("role")
                                except Exception:
                                    role_attr = None
                                if tag == "button" or (role_attr or "").lower() == "button":
                                    preferred.append(cand)
                                else:
                                    others.append(cand)

                            async def _pick_visible(first_list, second_list):
                                for c in first_list:
                                    try:
                                        bb = await c.bounding_box()
                                        if bb and bb.get("width", 0) > 0 and bb.get("height", 0) > 0:
                                            return c
                                    except Exception:
                                        continue
                                for c in second_list:
                                    try:
                                        bb = await c.bounding_box()
                                        if bb and bb.get("width", 0) > 0 and bb.get("height", 0) > 0:
                                            return c
                                    except Exception:
                                        continue
                                return None

                            picked = await _pick_visible(preferred, others)
                            if picked:
                                return picked

                            # As a last resort, allow contains match but verify text equals after trimming
                            try:
                                approx = await f.query_selector_all(f"[aria-label*='{vv}']")
                                for cand in approx:
                                    try:
                                        aria_val = await cand.get_attribute("aria-label")
                                        if (aria_val or "").strip() == vv.strip():
                                            bb = await cand.bounding_box()
                                            if bb and bb.get("width", 0) > 0 and bb.get("height", 0) > 0:
                                                return cand
                                    except Exception:
                                        continue
                            except Exception:
                                pass

                            # Final generic fallback: try other attribute/text-based strategies with same value
                            try:
                                # data-testid / automation id
                                el = await f.query_selector(f"[data-testid='{vv}']")
                                if not el:
                                    el = await f.query_selector(f"[data-testid*='{vv}']")
                                if not el:
                                    el = await f.query_selector(f"[data-automation-id*='{vv}']")
                                # placeholder/title
                                if not el:
                                    el = await f.query_selector(f"[placeholder*='{vv}']")
                                if not el:
                                    el = await f.query_selector(f"[title*='{vv}']")
                                # visible text
                                if not el:
                                    el = await f.query_selector(f"button:has-text('{vv}')") or \
                                         await f.query_selector(f"[role='button']:has-text('{vv}')") or \
                                         await f.query_selector(f":text-is('{vv}')") or \
                                         await f.query_selector(f":has-text('{vv}')")
                                if el:
                                    return el
                            except Exception:
                                pass
                            return None
                        elif loc == "role":
                            el = await f.query_selector(f"[role='{vv}']")
                        elif loc == "text":
                            # DEBUG: Show all elements with similar text content
                            try:
                                all_text_elements = await f.query_selector_all(f":has-text('{raw_value}')")
                                print(f"[DEBUG] Found {len(all_text_elements)} elements with text containing '{raw_value}':")
                                for i, elem in enumerate(all_text_elements[:5]):  # Show first 5
                                    try:
                                        tag = await elem.evaluate("el => el.tagName.toLowerCase()")
                                        aria = await elem.get_attribute("aria-label")
                                        text = await elem.text_content()
                                        class_name = await elem.get_attribute("class")
                                        print(f"  [{i}] <{tag}> aria-label='{aria}' class='{class_name}' text='{text}'")
                                    except:
                                        pass
                            except Exception as e:
                                print(f"[DEBUG] Couldn't search for similar text elements: {e}")
                            
                            # Prefer buttons and interactive elements when searching by text
                            el = await f.query_selector(f"button:has-text('{vv}')")
                            if not el:
                                el = await f.query_selector(f"[role='button']:has-text('{vv}')")
                            if not el:
                                el = await f.query_selector(f"[data-testid*='button']:has-text('{vv}')")
                            if not el:
                                el = await f.query_selector(f"[data-tid*='button']:has-text('{vv}')")
                            # If still not found, try any clickable element
                            if not el:
                                el = await f.query_selector(f"[onclick]:has-text('{vv}')")
                            if not el:
                                el = await f.query_selector(f"[tabindex]:has-text('{vv}')")
                            # Last resort: any element with exact text
                            if not el:
                                el = await f.query_selector(f":text-is('{vv}')")
                            if not el:
                                el = await f.query_selector(f":has-text('{vv}')")
                            # If step refers to an app from a list, target app tiles/cards
                            if not el:
                                el = await f.query_selector(f"[data-testid^='store-item']:has-text('{vv}')")
                            if not el:
                                el = await f.query_selector(f"[role='listitem']:has-text('{vv}')")
                            if not el:
                                el = await f.query_selector(f"[data-automation-id*='app'], [data-automationid*='app'] :has-text('{vv}')")
                        elif loc == "placeholder":
                            el = await f.query_selector(f"[placeholder='{vv}']")
                        elif loc == "title":
                            el = await f.query_selector(f"[title='{vv}']")
                            # If exact title match found, return it immediately
                            if el:
                                return el
                            # Try button with title
                            if not el:
                                el = await f.query_selector(f"button[title='{vv}']")
                            if not el:
                                el = await f.query_selector(f"[role='button'][title='{vv}']")
                            # No fallbacks for title - if exact match not found, return None
                            if el:
                                return el
                            return None
                        elif loc == "id":
                            el = await f.query_selector(f"#{vv}")
                        elif loc == "name":
                            el = await f.query_selector(f"[name='{vv}']")
                        elif loc == "data-testid":
                            el = await f.query_selector(f"[data-testid='{vv}']")
                        elif loc == "data-telemetry-id":
                            el = await f.query_selector(f"[data-telemetry-id='{vv}']")
                        elif loc == "xpath":
                            # Handle XPath locators (raw, without variants)
                            try:
                                el = await f.query_selector(f"xpath={raw_value}")
                            except Exception as e:
                                print(f"[DEBUG] XPath query failed: {e}")
                                el = None
                        else:
                            el = None
                        
                        # DEBUG: Log what element was found
                        if el:
                            try:
                                tag_name = await el.evaluate("el => el.tagName.toLowerCase()")
                                aria_label = await el.get_attribute("aria-label")
                                text_content = await el.text_content()
                                class_name = await el.get_attribute("class")
                                print(f"[DEBUG] Found element: <{tag_name}> aria-label='{aria_label}' class='{class_name}' text='{text_content}'")
                            except Exception as e:
                                print(f"[DEBUG] Found element but couldn't get details: {e}")
                        
                        if el:
                            return el
                    except Exception:
                        continue
                return None

            # Retry across refreshed contexts to handle DOM changes
            element_found = False
            attempts = 3  # Reduced from 6 to speed up execution
            original_locator = locator  # remember the user's/LLM's chosen locator
            primary_locator_attempts = 1  # Reduced from 2
            
            # Check if page is still valid before starting attempts
            try:
                await page.evaluate("() => document.body.offsetHeight")
            except Exception as e:
                result["error"] = f"Page is no longer valid: {e}"
                return result
            
            for attempt in range(attempts):
                allow_fallbacks = attempt >= primary_locator_attempts
                
                # Validate page state before each attempt
                try:
                    await page.evaluate("() => document.body.offsetHeight")
                except Exception as e:
                    print(f"[DEBUG] Page validation failed on attempt {attempt + 1}: {e}")
                    if attempt == attempts - 1:  # Last attempt
                        result["error"] = f"Page became invalid during element search: {e}"
                        return result
                    continue
                # Fast path: use Playwright locator directly for aria-label exact matches and act immediately
                if locator == "aria-label" and (original_locator == "aria-label" or allow_fallbacks):
                    try:
                        # Try both with and without a trailing period, prioritizing the dotted variant
                        variants = _value_variants(value)
                        # Ensure dotted variant is first if present
                        variants = sorted(variants, key=lambda s: 0 if s.endswith(".") else 1)
                        for vv in variants:
                            try:
                                pl = page.get_by_label(vv, exact=True)
                                handle = await pl.first.element_handle()
                                if not handle:
                                    continue
                                # Bring into view
                                try:
                                    await handle.scroll_into_view_if_needed()
                                except Exception:
                                    pass
                                # Try clicking the labeled node
                                try:
                                    if action_type == "click":
                                        await handle.click(timeout=2000)
                                    else:
                                        await handle.fill(input_text, timeout=2000)
                                    result["success"] = True
                                    result["details"]["action_performed"] = "click" if action_type == "click" else "type"
                                    if action_type == "type":
                                        result["details"]["input_text"] = input_text
                                    result["details"]["frame"] = "page-locator"
                                    result["details"]["element_info"] = {"aria-label": vv}
                                    try:
                                        await page.wait_for_timeout(300)
                                    except Exception:
                                        pass
                                    return result
                                except Exception:
                                    # If the node isn't directly clickable (e.g., DIV), click its closest button ancestor
                                    try:
                                        anc = await handle.evaluate_handle("el => el.closest('button, [role=\\'button\\']') || el")
                                        anc_el = anc.as_element() if anc else None
                                        if anc_el:
                                            try:
                                                await anc_el.scroll_into_view_if_needed()
                                            except Exception:
                                                pass
                                            try:
                                                if action_type == "click":
                                                    await anc_el.click(timeout=2000)
                                                else:
                                                    await anc_el.fill(input_text, timeout=2000)
                                            except Exception:
                                                # Coordinate click fallback
                                                try:
                                                    bb = await anc_el.bounding_box()
                                                    if bb and action_type == "click":
                                                        await page.mouse.click(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
                                                    else:
                                                        raise Exception("No bounding box for ancestor button or wrong action")
                                                except Exception:
                                                    raise
                                            result["success"] = True
                                            result["details"]["action_performed"] = "click" if action_type == "click" else "type"
                                            if action_type == "type":
                                                result["details"]["input_text"] = input_text
                                            result["details"]["frame"] = "page-locator-ancestor"
                                            result["details"]["element_info"] = {"aria-label": vv, "clicked": "ancestor-button"}
                                            try:
                                                await page.wait_for_timeout(300)
                                            except Exception:
                                                pass
                                            return result
                                    except Exception:
                                        # As last resort, coordinate click on labeled node
                                        try:
                                            bb = await handle.bounding_box()
                                            if bb and action_type == "click":
                                                await page.mouse.click(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
                                                result["success"] = True
                                                result["details"]["action_performed"] = "click"
                                                result["details"]["frame"] = "page-locator-coords"
                                                result["details"]["element_info"] = {"aria-label": vv, "clicked": "coords"}
                                                return result
                                        except Exception:
                                            continue
                            except Exception:
                                continue
                    except Exception:
                        pass
                
                # First attempt: use Playwright locators directly when possible to avoid stale handles
                try:
                    ploc = None
                    # Special-case: Teams Calendar "New event" button accessible name fallback (only after primary locator attempts)
                    if allow_fallbacks and action_type == "click" and original_locator == "aria-label" and isinstance(value, str) and "create a new event" in value.lower():
                        try:
                            # Prefer role-based name matching first
                            ploc = page.get_by_role("button", name=re.compile(r"^\s*New\s*event\s*$", re.IGNORECASE))
                            await ploc.first.wait_for(state="visible", timeout=2000)
                            handle = await ploc.first.element_handle()
                            if handle:
                                el = handle
                                frame = page.main_frame
                                scope = None
                                element_found = True
                        except Exception:
                            ploc = None
                        if not element_found:
                            try:
                                # Text-based fallback
                                ploc = page.get_by_text(re.compile(r"^\s*New\s*event\s*$", re.IGNORECASE))
                                await ploc.first.wait_for(state="visible", timeout=1500)
                                handle = await ploc.first.element_handle()
                                if handle:
                                    el = handle
                                    frame = page.main_frame
                                    scope = None
                                    element_found = True
                            except Exception:
                                ploc = None
                    if not element_found and locator == "aria-label" and (original_locator == "aria-label" or allow_fallbacks):
                        for vv in _value_variants(value):
                            try:
                                ploc = page.get_by_label(vv, exact=True)
                                await ploc.first.wait_for(state="visible", timeout=2000)
                                # If typing, prefer focus() then fill/type on locator
                                handle = await ploc.first.element_handle()
                                if handle:
                                    el = handle
                                    frame = page.main_frame
                                    scope = None
                                    element_found = True
                                    break
                            except Exception:
                                ploc = None
                    elif not element_found and locator == "text" and (original_locator == "text" or allow_fallbacks):
                        for vv in _value_variants(value):
                            try:
                                ploc = page.get_by_text(vv, exact=True)
                                await ploc.first.wait_for(state="visible", timeout=2000)
                                handle = await ploc.first.element_handle()
                                if handle:
                                    el = handle
                                    frame = page.main_frame
                                    scope = None
                                    element_found = True
                                    break
                            except Exception:
                                ploc = None
                    elif not element_found and locator == "role" and (original_locator == "role" or allow_fallbacks):
                        try:
                            ploc = page.get_by_role(value)
                            await ploc.first.wait_for(state="visible", timeout=2000)
                            handle = await ploc.first.element_handle()
                            if handle:
                                el = handle
                                frame = page.main_frame
                                scope = None
                                element_found = True
                        except Exception:
                            ploc = None

                    if element_found and el:
                        # We found via locator; skip manual frame traversal this attempt
                        pass
                    else:
                        # Only do manual frame traversal after we allow fallbacks
                        if not allow_fallbacks:
                            # Wait before next attempt
                            await page.wait_for_timeout(500)
                            continue
                        # Recollect frames and detect active modal dialogs each attempt
                        frames = self._collect_all_frames(page)
                        dialog_scopes = []
                        for frame in frames:
                            try:
                                dialogs = await frame.query_selector_all(
                                    "[role='dialog'], [aria-modal='true'], .fui-DialogBody, [data-tid='app-details-northstar-dialog'], #APP_DETAILS_DIALOG_ROOT_ID"
                                )
                            except Exception:
                                dialogs = []
                            for dlg in dialogs:
                                try:
                                    # Consider only visible dialogs
                                    db = await dlg.bounding_box()
                                    if db and db.get("width", 0) > 0 and db.get("height", 0) > 0:
                                        dialog_scopes.append((frame, dlg))
                                except Exception:
                                    continue

                        # If any modal dialogs are present, restrict search to them; else search whole frames
                        search_targets = dialog_scopes if dialog_scopes else [(f, None) for f in frames]
                        modal_present = len(dialog_scopes) > 0

                        for frame, scope in search_targets:
                            # When scoped to a dialog, run queries inside it
                            if scope is not None:
                                async def _find_in_scope(loc, val):
                                    # mirror _find_in_frame but scoped under the dialog root
                                    variant_list = [val] if loc == "xpath" else _value_variants(val)
                                    for vv in variant_list:
                                        try:
                                            if loc == "app_store_item":
                                                try:
                                                    cards = await scope.query_selector_all("[data-testid^='store-item'], [data-inp='store-item'], [role='option'][data-testid^='store-item']")
                                                except Exception:
                                                    cards = []
                                                for cand in cards:
                                                    try:
                                                        text = (await cand.inner_text()) or ""
                                                        if vv.strip().lower() in text.lower():
                                                            bb = await cand.bounding_box()
                                                            if bb and bb.get('width',0) > 0 and bb.get('height',0) > 0:
                                                                return cand
                                                    except Exception:
                                                        continue
                                                # Fallbacks inside dialog
                                                try:
                                                    elc = await scope.query_selector(f"button:has-text('{vv}')")
                                                    if elc:
                                                        return elc
                                                except Exception:
                                                    pass
                                                try:
                                                    elc = await scope.query_selector(f"[role='option']:has-text('{vv}')")
                                                    if elc:
                                                        return elc
                                                except Exception:
                                                    pass
                                                continue
                                            if loc == "app_store_item_index":
                                                try:
                                                    idx = int(val)
                                                except Exception:
                                                    idx = 0
                                                try:
                                                    cards = await scope.query_selector_all("[data-testid^='store-item'], [data-inp='store-item'], [role='option'][data-testid^='store-item']")
                                                except Exception:
                                                    cards = []
                                                visible_cards = []
                                                for cand in cards:
                                                    try:
                                                        bb = await cand.bounding_box()
                                                        if bb and bb.get('width',0) > 0 and bb.get('height',0) > 0:
                                                            visible_cards.append(cand)
                                                    except Exception:
                                                        continue
                                                if idx < len(visible_cards):
                                                    return visible_cards[idx]
                                                continue
                                            elc = None
                                            if loc == "aria-label":
                                                # STRICT: Only look for exact aria-label matches in dialog scope
                                                elc = await scope.query_selector(f"[aria-label='{vv}']")
                                                if not elc:
                                                    elc = await scope.query_selector(f"button[aria-label='{vv}']")
                                                if not elc:
                                                    elc = await scope.query_selector(f"[role='button'][aria-label='{vv}']")
                                                # No fallbacks for aria-label in dialog scope
                                                if elc:
                                                    return elc
                                            elif loc == "role":
                                                elc = await scope.query_selector(f"[role='{vv}']")
                                            elif loc == "text":
                                                # Prefer buttons and interactive elements when searching by text in dialog scope
                                                elc = await scope.query_selector(f"button:has-text('{vv}')")
                                                if not elc:
                                                    elc = await scope.query_selector(f"[role='button']:has-text('{vv}')")
                                                if not elc:
                                                    elc = await scope.query_selector(f"[data-testid*='button']:has-text('{vv}')")
                                                if not elc:
                                                    elc = await scope.query_selector(f"[data-tid*='button']:has-text('{vv}')")
                                                # If still not found, try any clickable element
                                                if not elc:
                                                    elc = await scope.query_selector(f"[onclick]:has-text('{vv}')")
                                                if not elc:
                                                    elc = await scope.query_selector(f"[tabindex]:has-text('{vv}')")
                                                # Last resort: any element with exact text
                                                if not elc:
                                                    elc = await scope.query_selector(f":text-is('{vv}')")
                                                if not elc:
                                                    elc = await scope.query_selector(f":has-text('{vv}')")
                                                # Common dialog actions
                                                if not elc:
                                                    elc = await scope.query_selector(f"button:has-text('{vv}')")
                                                if not elc:
                                                    elc = await scope.query_selector(f"[role='button']:has-text('{vv}')")
                                            elif loc == "placeholder":
                                                elc = await scope.query_selector(f"[placeholder='{vv}']")
                                            elif loc == "title":
                                                elc = await scope.query_selector(f"[title='{vv}']")
                                                # If exact title match found, return it immediately
                                                if elc:
                                                    return elc
                                                # Try button with title
                                                if not elc:
                                                    elc = await scope.query_selector(f"button[title='{vv}']")
                                                if not elc:
                                                    elc = await scope.query_selector(f"[role='button'][title='{vv}']")
                                                # No fallbacks for title - if exact match not found, return None
                                                if elc:
                                                    return elc
                                                continue
                                            elif loc == "id":
                                                elc = await scope.query_selector(f"#{vv}")
                                            elif loc == "name":
                                                elc = await scope.query_selector(f"[name='{vv}']")
                                            elif loc == "data-testid":
                                                elc = await scope.query_selector(f"[data-testid='{vv}']")
                                            elif loc == "data-telemetry-id":
                                                elc = await scope.query_selector(f"[data-telemetry-id='{vv}']")
                                            elif loc == "xpath":
                                                # Handle XPath locators (raw, without variants)
                                                try:
                                                    elc = await scope.query_selector(f"xpath={val}")
                                                except Exception as e:
                                                    print(f"[DEBUG] XPath query failed: {e}")
                                                    elc = None
                                            # Extra fallbacks inside dialog content root
                                            if not elc:
                                                elc = await scope.query_selector(f"#APP_DETAILS_DIALOG_ROOT_ID button:has-text('{vv}')")
                                            if not elc:
                                                elc = await scope.query_selector(f"#APP_DETAILS_DIALOG_ROOT_ID [role='button']:has-text('{vv}')")
                                            # Teams app dialog specific selectors within scope
                                            if not elc:
                                                elc = await scope.query_selector(f"[data-tid*='open'], [data-tid*='launch']:has-text('{vv}')")
                                            if not elc:
                                                elc = await scope.query_selector(f"[data-tid*='try'], [data-tid*='start']:has-text('{vv}')")
                                            if not elc:
                                                elc = await scope.query_selector(f"[data-tid*='add'], [data-tid*='install']:has-text('{vv}')")
                                            # Specific Teams app button selectors within scope
                                            if not elc:
                                                elc = await scope.query_selector(f"[data-testid='open-app']")
                                            if not elc:
                                                elc = await scope.query_selector(f"[data-testid='try-it-button']")
                                            if not elc:
                                                elc = await scope.query_selector(f"[data-testid='install-app-btn']")
                                            if elc:
                                                return elc
                                        except Exception:
                                            continue
                                    return None

                                el = await _find_in_scope(locator, value)
                            else:
                                el = await _find_in_frame(frame, locator, value)

                            if not el:
                                continue
                            
                            # If the selected element is a non-clickable wrapper (e.g., SPAN inside a card),
                            # elevate to the closest clickable ancestor (buttons, option cards, store-item cards)
                            try:
                                anc = await el.evaluate_handle(
                                    "el => {\n"
                                    "  const selector = \"button, [role=\\'button\\'], [role=\\'option\\'], [data-testid^=\\'store-item\\'], .fui-Card\";\n"
                                    "  const a = el.closest(selector);\n"
                                    "  return a || el;\n"
                                    "}"
                                )
                                anc_el = anc.as_element() if anc else None
                                if anc_el:
                                    el = anc_el
                            except Exception:
                                pass
                            
                            # DEBUG: Log which element was selected for action
                            try:
                                tag_name = await el.evaluate("el => el.tagName.toLowerCase()")
                                aria_label = await el.get_attribute("aria-label")
                                text_content = await el.text_content()
                                class_name = await el.get_attribute("class")
                                print(f"[DEBUG] Selected element for action: <{tag_name}> aria-label='{aria_label}' class='{class_name}' text='{text_content}'")
                            except Exception as e:
                                print(f"[DEBUG] Couldn't get element details: {e}")
                                # If we can't get element details, the element might be detached, try next attempt
                                continue
                            
                            # Verify element is still attached and has valid bounding box. If invalid, try to walk up until one is clickable/visible
                            try:
                                bbox = await el.bounding_box()
                                if not bbox or bbox["width"] <= 0 or bbox["height"] <= 0:
                                    try:
                                        up = await el.evaluate_handle(
                                            "el => {\n"
                                            "  let n = el;\n"
                                            "  const limit = 5;\n"
                                            "  let steps = 0;\n"
                                            "  while (n && steps < limit) {\n"
                                            "    if (n.getBoundingClientRect && n.getBoundingClientRect().width > 0 && n.getBoundingClientRect().height > 0) {\n"
                                            "      return n;\n"
                                            "    }\n"
                                            "    n = n.parentElement;\n"
                                            "    steps++;\n"
                                            "  }\n"
                                            "  return el;\n"
                                            "}"
                                        )
                                        up_el = up.as_element() if up else None
                                        if up_el:
                                            el = up_el
                                            bbox = await el.bounding_box()
                                    except Exception:
                                        pass
                                # Even if bbox is still invalid, do not skip immediately; we'll still try JS/force click paths below
                                if not bbox or bbox["width"] <= 0 or bbox["height"] <= 0:
                                    print(f"[DEBUG] Element has invalid bounding box after ancestor elevation; will attempt JS/force click anyway")
                            except Exception as e:
                                print(f"[DEBUG] Element bounding box check failed: {e}, trying next attempt")
                                continue
                            
                            # Additional validation: check if the frame is still attached
                            try:
                                if scope is not None:
                                    # Check if scope frame is still attached
                                    await scope.evaluate("() => document.body.offsetHeight")
                                else:
                                    # Check if main frame is still attached
                                    await frame.evaluate("() => document.body.offsetHeight")
                            except Exception as e:
                                print(f"[DEBUG] Frame validation failed: {e}, trying next attempt")
                                continue
                            
                            # If we reach here, we have a valid element in a valid frame
                            element_found = True
                            break
                    
                    if element_found:
                        break
                    
                    # Wait before next attempt and refresh page context
                    if attempt < attempts - 1:
                        print(f"[DEBUG] Element not found on attempt {attempt + 1}, retrying...")
                        await page.wait_for_timeout(200)  # Reduced from 500 to speed up
                        try:
                            await page.evaluate("() => document.body.offsetHeight")  # Trigger reflow
                        except Exception:
                            pass
                except Exception:
                    # If the locator path throws, fall back to manual frame traversal in next loop iteration
                    pass

            if not element_found:
                # Final page-level locator fallback, especially for aria-label targets
                try:
                    if locator == "aria-label":
                        # Try page-level aria-label search as last resort
                        for vv in _value_variants(value):
                            try:
                                ploc = page.get_by_label(vv, exact=True)
                                await ploc.wait_for(timeout=2000)
                                el = await ploc.element_handle()
                                if el:
                                    bbox = await el.bounding_box()
                                    if bbox and bbox["width"] > 0 and bbox["height"] > 0:
                                        element_found = True
                                        frame = page.main_frame
                                        scope = None
                                        break
                            except Exception:
                                continue
                except Exception:
                    pass

            if element_found and el:
                # Ensure dialog is in view when scoped
                if scope is not None:
                    try:
                        await scope.scroll_into_view_if_needed()
                    except Exception:
                        pass
                await el.scroll_into_view_if_needed()
                await page.wait_for_timeout(100)
                
                if action_type == "click":
                    click_success = False
                    max_click_attempts = 3
                    
                    for click_attempt in range(max_click_attempts):
                        try:
                            # First, verify the element is truly ready for interaction
                            if not await self._wait_for_element_interaction_ready(el, frame, scope):
                                print(f"[DEBUG] Element is not ready for interaction on attempt {click_attempt + 1}")
                                if click_attempt == max_click_attempts - 1:
                                    raise Exception("Element is not ready for interaction after all attempts")
                                continue
                            
                            # Try regular click first
                            try:
                                await el.click()
                            except Exception as ec1:
                                # If span is non-interactive, click center coordinates
                                try:
                                    bb = await el.bounding_box()
                                    if bb:
                                        await page.mouse.click(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
                                        click_success = True
                                        print(f"[DEBUG] Coordinate click fallback successful on element (attempt {click_attempt + 1})")
                                        break
                                except Exception:
                                    # As a final fallback in this attempt, try JavaScript click on the element
                                    try:
                                        await el.evaluate("(node) => { try { node.click(); } catch(e) { node.dispatchEvent(new MouseEvent('click', {bubbles:true,cancelable:true})); } }")
                                        click_success = True
                                        print(f"[DEBUG] JavaScript click fallback successful on element (attempt {click_attempt + 1})")
                                        break
                                    except Exception:
                                        raise ec1
                            click_success = True
                            print(f"[DEBUG] Regular click successful on element (attempt {click_attempt + 1})")
                            break
                        except Exception as e1:
                            print(f"[DEBUG] Regular click failed on attempt {click_attempt + 1}: {e1}")
                            
                            if click_attempt < max_click_attempts - 1:
                                # Wait a bit before retrying
                                await page.wait_for_timeout(300)
                                continue
                            
                            # On last attempt, try fallback methods
                            try:
                                # If regular click fails, try force click
                                if not modal_present:
                                    await el.click(force=True)
                                    click_success = True
                                    print(f"[DEBUG] Force click successful on element")
                                    break
                                else:
                                    print(f"[DEBUG] Force click skipped due to modal presence")
                            except Exception as e2:
                                print(f"[DEBUG] Force click failed: {e2}")
                                try:
                                    # Final fallback: click at element center coordinates
                                    bbox = await el.bounding_box()
                                    if bbox:
                                        await page.mouse.click(bbox["x"] + bbox["width"] / 2, bbox["y"] + bbox["height"] / 2)
                                        click_success = True
                                        print(f"[DEBUG] Mouse click at coordinates successful")
                                        break
                                except Exception as e3:
                                    print(f"[DEBUG] Mouse click at coordinates failed: {e3}")
                                    # Last resort: try to find the element again and click
                                    try:
                                        # Re-find the element in case it was detached
                                        aria_label = await el.get_attribute("aria-label")
                                        if aria_label:
                                            if scope is not None:
                                                new_el = await scope.query_selector(f"[aria-label='{aria_label}']")
                                            else:
                                                new_el = await frame.query_selector(f"[aria-label='{aria_label}']")
                                            
                                            if new_el and await self._is_element_clickable(new_el):
                                                await new_el.click()
                                                click_success = True
                                                print(f"[DEBUG] Re-found element click successful")
                                                break
                                            else:
                                                print(f"[DEBUG] Re-found element is not clickable")
                                        else:
                                            print(f"[DEBUG] Could not get aria-label for re-finding element")
                                    except Exception as e4:
                                        print(f"[DEBUG] Re-find and click failed: {e4}")
                    
                    if click_success:
                        result["details"]["action_performed"] = "click"
                        print(f"[SUCCESS] Element clicked successfully")
                    else:
                        raise Exception("All click attempts failed")
                    
                    # After any click action, wait for DOM changes and re-collect context
                    try:
                        await page.wait_for_timeout(300)  # Wait for potential DOM updates
                        # Force a fresh page context collection for next step
                        await page.evaluate("() => document.body.offsetHeight")  # Trigger reflow
                    except Exception:
                        pass  # Continue even if refresh fails
                        
                elif action_type == "type":
                    typed = False
                    max_type_attempts = 3
                    
                    for type_attempt in range(max_type_attempts):
                        try:
                            # First, verify the element is truly ready for interaction
                            if not await self._wait_for_element_interaction_ready(el, frame, scope):
                                print(f"[DEBUG] Element is not ready for interaction on attempt {type_attempt + 1}")
                                if type_attempt == max_type_attempts - 1:
                                    raise Exception("Element is not ready for interaction after all attempts")
                                continue
                            
                            # Try regular fill first
                            await el.fill(input_text)
                            typed = True
                            print(f"[DEBUG] Regular fill successful on element (attempt {type_attempt + 1})")
                            break
                        except Exception as e1:
                            print(f"[DEBUG] Regular fill failed on attempt {type_attempt + 1}: {e1}")
                            
                            if type_attempt < max_type_attempts - 1:
                                # Wait a bit before retrying
                                await page.wait_for_timeout(300)
                                continue
                            
                            # On last attempt, try fallback methods
                            
                            # Special handling for Teams textboxes
                            if "teams.microsoft.com" in page.url or "teams" in page.url.lower():
                                print(f"[DEBUG] Detected Teams page, trying Teams-specific textbox handling...")
                                if await self._type_in_teams_textbox(el, input_text, frame, scope):
                                    typed = True
                                    print(f"[DEBUG] Teams textbox typing successful")
                                    break
                            
                            if not typed:
                                try:
                                    # Try Playwright's placeholder targeting if value looks like a placeholder
                                    if locator == "placeholder":
                                        loc2 = frame.get_by_placeholder(value)
                                        await loc2.fill(input_text)
                                        typed = True
                                        print(f"[DEBUG] Placeholder fill successful")
                                        break
                                except Exception as e2:
                                    print(f"[DEBUG] Placeholder fill failed: {e2}")
                            
                            if not typed:
                                try:
                                    # Try contenteditable / textbox role typing
                                    contenteditable = await el.get_attribute("contenteditable")
                                except Exception:
                                    contenteditable = None
                                try:
                                    role = await el.get_attribute("role")
                                except Exception:
                                    role = None
                                
                                try:
                                    if contenteditable == "true" or role == "textbox":
                                        await el.focus()
                                        await page.keyboard.type(input_text, delay=20)
                                        typed = True
                                        print(f"[DEBUG] Keyboard typing successful")
                                        break
                                    else:
                                        print(f"[DEBUG] Element is not contenteditable or textbox role")
                                except Exception as e3:
                                    print(f"[DEBUG] Keyboard typing failed: {e3}")
                            
                            if not typed:
                                try:
                                    # Final fallback via JS set value if it's an input-like element
                                    await el.evaluate("(el, v) => { if ('value' in el) { el.value = v; el.dispatchEvent(new Event('input', { bubbles: true })); } }", input_text)
                                    typed = True
                                    print(f"[DEBUG] JavaScript value setting successful")
                                    break
                                except Exception as e4:
                                    print(f"[DEBUG] JavaScript value setting failed: {e4}")
                            
                            # Last resort: try to find the element again and type
                            if not typed:
                                try:
                                    print(f"[DEBUG] Trying to re-find element for typing...")
                                    aria_label = await el.get_attribute("aria-label")
                                    if aria_label:
                                        if scope is not None:
                                            new_el = await scope.query_selector(f"[aria-label='{aria_label}']")
                                        else:
                                            new_el = await frame.query_selector(f"[aria-label='{aria_label}']")
                                        
                                        if new_el and await self._is_element_clickable(new_el):
                                            await new_el.fill(input_text)
                                            typed = True
                                            print(f"[DEBUG] Re-found element typing successful")
                                            break
                                        else:
                                            print(f"[DEBUG] Re-found element is not typeable")
                                    else:
                                        print(f"[DEBUG] Could not get aria-label for re-finding element")
                                except Exception as e5:
                                    print(f"[DEBUG] Re-find and type failed: {e5}")
                    
                    if typed:
                        result["details"]["action_performed"] = "type"
                        result["details"]["input_text"] = input_text
                        print(f"[SUCCESS] Text typed successfully: '{input_text}'")
                    else:
                        raise Exception("All typing attempts failed")
                    
                    # After typing, also refresh context for potential UI updates
                    try:
                        await page.wait_for_timeout(200)
                        await page.evaluate("() => document.body.offsetHeight")
                    except Exception:
                        pass
                        
                elif action_type == "hover":
                    await el.hover()
                    result["details"]["action_performed"] = "hover"
                elif action_type == "scroll":
                    await el.scroll_into_view_if_needed()
                    result["details"]["action_performed"] = "scroll"
                    
                result["success"] = True
                result["details"]["frame"] = self._compute_frame_path(frame)
                result["details"]["element_info"] = {
                    "tag": await el.evaluate("el => el.tagName"),
                    "text": await el.inner_text(),
                    "aria-label": await el.get_attribute("aria-label")
                }
            else:
                result["error"] = f"Element not found with {locator}='{value}' in any frame"
                
        except Exception as e:
            result["error"] = str(e)
            result["details"]["exception"] = str(e)
        
        # Record action in history
        self.action_history.append({
            "step": action.get("step", ""),
            "action": action,
            "result": result,
            "timestamp": datetime.now().isoformat()
        })
        
        return result

    async def _get_iframe_frame_by_path(self, page: Page, frame_path: str) -> Optional[Page]:
        """
        Thin wrapper around iframe utilities.
        Kept for backward compatibility; core logic lives in utils.helpers.iframes_utils.
        """
        return await get_iframe_frame_by_path(page, frame_path)

    async def check_and_refresh_iframe_content(self, page: Page) -> Dict[str, Any]:
        """
        Thin wrapper around iframe utilities.
        Kept for backward compatibility; core logic lives in utils.helpers.iframes_utils.
        """
        return await check_and_refresh_iframe_content(page)

    async def get_iframe_page_source(self, page: Page, iframe_id: str) -> Dict[str, Any]:
        """
        Thin wrapper around iframe utilities.
        Kept for backward compatibility; core logic lives in utils.helpers.iframes_utils.
        """
        return await get_iframe_page_source(page, iframe_id)

    async def _prepare_iframe_context_for_llm(self, page: Page, iframe_status: Dict[str, Any]) -> Dict[str, Any]:
        """
        Thin wrapper around iframe utilities.
        Kept for backward compatibility; core logic lives in utils.helpers.iframes_utils.
        """
        # Note: page is currently unused – kept for signature compatibility.
        return await prepare_iframe_context_for_llm(iframe_status)

    async def run_natural_test_step(self, page: Page, step: str) -> Dict[str, Any]:
        """Main method to execute a natural language test step."""
        print(f"\n[INFO] Executing step: {step}")
        
        # Check if this is a verification step that can skip iframe logic
        try:
            verify_match = re.search(
                r'verify\s+(?:that\s+)?["“\'](.+?)["”\'].*?(?:text\s+)?(?:is\s+visible|on\s+screen)?',
                step,
                re.IGNORECASE,
            )
            is_verify_step = verify_match is not None
        except Exception as verify_err:
            print(f"[DEBUG] Verify step detection failed: {verify_err}")
            is_verify_step = False

        if is_verify_step:
            print("[DEBUG] Detected verification step, skipping iframe collection for perf.")
            minimal_context = {
                "url": page.url,
                "title": await page.title(),
                "elements_summary": []  # Not needed for verify_ocr
            }
            action = await self.map_natural_step_to_action(step, minimal_context)
            print(f"[INFO] Mapped action: {action.get('description', '')} "
                  f"(locator={action.get('locator')}, value={action.get('value')}, "
                  f"confidence: {action.get('confidence', 0)})")
            result = await self.execute_action(page, action)
            if result.get("success"):
                print(f"[SUCCESS] {action.get('description', step)}")
            else:
                print(f"[FAILED] '{step}': {result.get('error')}")
            self.current_context.update({
                "last_action": action.get("description", step),
                "last_element": result.get("details", {}).get("element_info", {}),
                "current_frame": "main"
            })
            result["initial_iframe_status"] = {"iframes_found": 0, "accessible_iframes": 0}
            return result

        # Only click Apps when the step explicitly commands it
        step_lower = step.lower()
        # Gate: wait until Chat button is visible before executing any step
        try:
            chat_visible = await self._wait_for_aria_label_visible_across_frames(
                page, "Chat (Ctrl+Shift+2)", timeout_seconds=120
            )
            if not chat_visible:
                # One more short wait as a grace period
                chat_visible = await self._wait_for_aria_label_visible_across_frames(
                    page, "Chat (Ctrl+Shift+2)", timeout_seconds=30
                )
            if not chat_visible:
                # Do not abort; proceed with best-effort since initial navigation UI might not yet expose Chat
                print("[WARN] Chat button not visible; proceeding with step execution anyway.")
        except Exception as e:
            # Do not abort; proceed best-effort
            print(f"[WARN] Failed while waiting for Chat button: {e}. Proceeding anyway.")

        # Wait for page to be ready before executing actions
        try:
            await self._wait_for_page_ready(page, timeout_seconds=10)
        except Exception as e:
            print(f"[DEBUG] Page ready check failed, continuing anyway: {e}")

        # ── Scoped "More" intercept ───────────────────────────────────────────────
        # Must run BEFORE the generic direct-locator fast-path, which would blindly
        # grab the first [aria-label="More"] on the page (often the left nav panel).
        # If the step asks to click More/... for a specific agent, route directly to
        # _click_more_for_agent_in_frame so it searches inside #agentBuilderList only.
        try:
            _more_m = re.search(
                r'\b(?:click|tap|press)\b.*?\b(?:more|\.\.\.)\b.*?\bfor\b\s+["\u201c\u2018]?(.+?)["\u201d\u2019]?\s*$',
                step,
                re.IGNORECASE,
            )
            if not _more_m:
                # Also handle: "Click on '...' button of 'AgentName'"  /  "Click More of AgentName"
                _more_m = re.search(
                    r'\b(?:click|tap|press)\b.*?\b(?:more|\.\.\.)\b.*?\bof\b\s+["\u201c\u2018]?(.+?)["\u201d\u2019]?\s*$',
                    step,
                    re.IGNORECASE,
                )
            if _more_m:
                _agent_name = _more_m.group(1).strip().strip('"\'')
                if _agent_name:
                    print(f"[DEBUG] Scoped More intercept: agent='{_agent_name}' — bypassing generic locator fast-path")
                    _more_ok = await self._click_more_for_agent_in_frame(page, _agent_name)
                    _more_result: Dict[str, Any] = {
                        "success": _more_ok,
                        "action": {"action": "click", "locator": "scoped-more", "value": "More", "description": step},
                        "timestamp": datetime.now().isoformat(),
                        "error": None if _more_ok else f"Could not find More button for agent '{_agent_name}'",
                        "details": {"scoped": True, "agent_name": _agent_name, "button": "More"},
                        "initial_iframe_status": {"iframes_found": 0, "accessible_iframes": 0},
                    }
                    if _more_ok:
                        print(f"[SUCCESS] Scoped More click succeeded for '{_agent_name}'")
                    else:
                        print(f"[FAILED] Scoped More click failed for '{_agent_name}'")
                    return _more_result
        except Exception as _more_err:
            print(f"[DEBUG] Scoped More intercept error: {_more_err} — falling through to generic fast-path")

        # ── Fluent UI / popup menu item fast-path ────────────────────────────────
        # Dropdown menus (Share / Edit / Uninstall / Download .zip file / …) rendered
        # with Fluent UI use [role="menuitem"] or .fui-MenuItem__content spans.
        # They live in the main frame's DOM (not deep iframes) and disappear quickly,
        # so we must click them as fast as possible — no LLM, no iframe scanning.
        try:
            _mi_m = re.search(
                r'\b(?:click|tap|select|choose|press)\b\s+(?:on\s+)?["\u201c\u2018]?(.+?)["\u201d\u2019]?\s*(?:menu\s*item|option|button)?\s*$',
                step,
                re.IGNORECASE,
            )
            _mi_target = _mi_m.group(1).strip().strip('"\'') if _mi_m else None
            if not _mi_target:
                # Fallback: extract quoted text from the step
                _q = re.search(r'["\u201c\u2018]([^"\u201d\u2019]+)["\u201d\u2019]', step)
                _mi_target = _q.group(1).strip() if _q else None

            if _mi_target:
                _menu_selectors = [
                    # Fluent UI menu item content span
                    f".fui-MenuItem__content",
                    # Standard ARIA menu items
                    f"[role='menuitem']",
                    f"[role='option']",
                    f"[role='menuitemradio']",
                    f"[role='menuitemcheckbox']",
                    # Fluent UI menu surface / popup containers
                    f".fui-MenuList [role='menuitem']",
                    f".fui-MenuPopover [role='menuitem']",
                ]
                _frames_mi = self._collect_all_frames(page)
                _mi_clicked = False
                for _fmi in _frames_mi:
                    try:
                        for _sel in _menu_selectors:
                            try:
                                _candidates = await _fmi.query_selector_all(_sel)
                                for _c in _candidates:
                                    try:
                                        _txt = (await _c.text_content() or "").strip()
                                        if _txt.lower() == _mi_target.lower():
                                            _bb = await _c.bounding_box()
                                            if _bb and _bb["width"] > 0 and _bb["height"] > 0:
                                                try:
                                                    await _c.scroll_into_view_if_needed()
                                                except Exception:
                                                    pass
                                                await _c.click(timeout=5000)
                                                print(f"[SUCCESS] Menu item fast-path clicked: '{_mi_target}'")
                                                _mi_clicked = True
                                                break
                                    except Exception:
                                        continue
                                if _mi_clicked:
                                    break
                            except Exception:
                                continue
                        if _mi_clicked:
                            break
                    except Exception:
                        continue

                if _mi_clicked:
                    return {
                        "success": True,
                        "action": {"action": "click", "locator": "menu-item-fast-path", "value": _mi_target, "description": step},
                        "timestamp": datetime.now().isoformat(),
                        "error": None,
                        "details": {"action_performed": "click", "menu_item": _mi_target, "frame": "menu-popup"},
                        "initial_iframe_status": {"iframes_found": 0, "accessible_iframes": 0},
                    }
        except Exception as _mi_err:
            print(f"[DEBUG] Menu item fast-path error: {_mi_err} — falling through")

        # Fast path: try direct click locators before any LLM or deep iframe analysis.
        direct_action = await self._try_direct_click_action(page, step)
        if direct_action:
            print("[DEBUG] Direct locator matched; executing without LLM.")
            direct_result = await self.execute_action(page, direct_action)
            if direct_result.get("success"):
                direct_result["initial_iframe_status"] = {"iframes_found": 0, "accessible_iframes": 0}
                return direct_result
            print(f"[WARN] Direct locator action failed, falling back to LLM: {direct_result.get('error')}")

        # STEP 1: Check for iframe elements first (use cache)
        print(f"[DEBUG] Checking for iframe elements before step execution...")
        iframe_status = await self.get_cached_iframe_content(page)
        print(f"[DEBUG] Found {iframe_status['iframes_found']} iframes, {iframe_status['accessible_iframes']} accessible")
        
        # STEP 2: If iframes are present, prepare context with element summaries
        enhanced_page_context = await self.get_page_context(page)
        if iframe_status['accessible_iframes'] > 0:
            print(f"[DEBUG] iframes detected - using cached element summaries for LLM analysis...")
            iframe_context = await prepare_iframe_context_for_llm(iframe_status)
            enhanced_page_context["iframe_context"] = iframe_context
            print(f"[DEBUG] Enhanced page context with iframe element summaries")
        
        # STEP 3 & 4: Map step to action using LLM and execute.
        # Use a single well-informed mapping pass to avoid retry cycles.
        max_action_attempts = 1
        last_result: Dict[str, Any] = {}
        previous_action: Dict[str, Any] = {}

        for attempt in range(1, max_action_attempts + 1):
            # For retries, provide previous_action in the page context so LLM can choose a different locator
            context_for_attempt = dict(enhanced_page_context)
            if previous_action:
                context_for_attempt["previous_action"] = {
                    "locator": previous_action.get("locator"),
                    "value": previous_action.get("value"),
                    "description": previous_action.get("description"),
                }

            # Map step to action using LLM with enhanced (and possibly augmented) context
            action = await self.map_natural_step_to_action(step, context_for_attempt)
            print(f"[INFO] Mapped action (attempt {attempt}): {action.get('description', '')} "
                  f"(locator={action.get('locator')}, value={action.get('value')}, "
                  f"confidence: {action.get('confidence', 0)})")

            # Execute the action
            result = await self.execute_action(page, action)
            last_result = result
            previous_action = action

            if result.get("success"):
                print(f"[SUCCESS] {action.get('description', step)}")
                # Update current context
                self.current_context.update({
                    "last_action": action.get("description", step),
                    "last_element": result.get("details", {}).get("element_info", {}),
                    "current_frame": result.get("details", {}).get("frame", "main")
                })
                break
            else:
                print(f"[FAILED] attempt {attempt} for '{step}': {result.get('error')}")
                # Before next attempt, give the page a brief chance to stabilize
                if attempt < max_action_attempts:
                    try:
                        await page.wait_for_timeout(1000)
                    except Exception:
                        pass
        
        # Update result with initial iframe status only
        last_result["initial_iframe_status"] = iframe_status
        
        return last_result

    async def perform_action(self, page: Page, action: dict) -> bool:
        """Legacy method for backward compatibility."""
        result = await self.execute_action(page, action)
        return result["success"]

    async def map_step_to_action(self, step: str, page_summary: str) -> dict:
        """Legacy method for backward compatibility."""
        # Create a mock page context for compatibility
        mock_context = {
            "url": "unknown",
            "title": "unknown",
            "elements_summary": []
        }
        action = await self.map_natural_step_to_action(step, mock_context)
        return {
            "action": action["action"],
            "locator": action["locator"],
            "value": action["value"],
            "input_text": action.get("input_text", ""),
            "description": action["description"]
        }

    async def summarize_page(self, page: Page, max_elements=50, max_html_chars=1000) -> str:
        """Legacy method for backward compatibility."""
        context = await self.get_page_context(page)
        return json.dumps(context, indent=2) 

    async def _find_element_in_frame(self, frame: Page, action_type: str, description: str, input_text: str = "") -> Optional[Locator]:
        """Shim that forwards to iframe helper for element discovery in a frame."""
        return await find_element_in_frame(frame, action_type, description, input_text)

    async def _find_element_in_frame_recursive(self, frame: Frame, action_type: str, description: str, input_text: str = "") -> Optional[Locator]:
        """Shim that forwards to iframe helper for recursive frame search."""
        return await find_element_in_frame_recursive(frame, action_type, description, input_text)

    async def _handle_chat_action(self, page: Page, action: Dict[str, Any], result: Dict[str, Any]) -> bool:
        pass

