import {
  useEffect,
  useEffectEvent,
  useLayoutEffect,
  useRef,
  useState,
  type PointerEvent as ReactPointerEvent,
} from 'react';

type Point = { x: number; y: number };
type DropSlot = {
  beforeTabId?: string;
  afterTabId?: string;
  islandId?: string;
  x: number;
  y: number;
  height: number;
};

type TabDragPreview = {
  tabId: string;
  x: number;
  y: number;
  width: number;
  height: number;
  compact: boolean;
  slot?: DropSlot;
};

type TabPosition = {
  element: HTMLElement;
  visual: DOMRect;
  layout: DOMRect;
  held?: boolean;
};

interface TabDrag {
  tabId: string;
  pointerId: number;
  button: HTMLElement;
  viewport: HTMLElement;
  start: Point;
  offset: Point;
  point: Point;
  width: number;
  height: number;
  compact: boolean;
  interrupted: Map<HTMLElement, Animation>;
  started: boolean;
  dirty?: boolean;
  cancelled?: boolean;
  frame?: number;
}

type TabLanding = {
  tabId: string;
  viewport: HTMLElement;
  before: Map<string, Point>;
  order: string;
};

const dragThreshold = 6;
const scrollEdge = 30;
const tabShift = '--tab-drag-shift';

function tabPositions(viewport: HTMLElement, held: Map<HTMLElement, Animation>): TabPosition[] {
  return Array.from(viewport.querySelectorAll<HTMLElement>('[data-tab-id]'), (element) => {
    const visual = element.getBoundingClientRect();
    // A second drag keeps settling neighbors where the person saw them on pickup.
    if (held.get(element)?.playState === 'paused') {
      return { element, visual, layout: visual, held: true };
    }
    const [x, y] = getComputedStyle(element).translate.split(' ').map(Number.parseFloat);
    return {
      element,
      visual,
      layout: new DOMRect(
        visual.left - (x || 0),
        visual.top - (y || 0),
        visual.width,
        visual.height,
      ),
    };
  });
}

function tabDropSlot(
  viewport: HTMLElement,
  tabs: TabPosition[],
  { x, y }: Point,
): DropSlot | undefined {
  const bounds = viewport.getBoundingClientRect();
  if (x < bounds.left || x >= bounds.right || y < bounds.top || y >= bounds.bottom) return;

  const strip = viewport.querySelector<HTMLElement>('.tab-strip');
  if (!strip) return;
  const slot = (rect: DOMRect, at: number, target: Partial<DropSlot> = {}): DropSlot => ({
    ...target,
    x: Math.max(bounds.left + 2, Math.min(bounds.right - 2, at)),
    y: rect.top,
    height: rect.height,
  });
  const hit = document.elementFromPoint(x, y);
  const island = hit?.closest<HTMLElement>('[data-island-id]');
  const islandId = island?.dataset.islandId;
  if (island) {
    const members = tabs.filter((tab) => tab.element.parentElement === island);
    if (!members.some(({ layout }) => x >= layout.left && x < layout.right)) {
      const last = members.at(-1);
      const rect = last?.layout ?? island.getBoundingClientRect();
      return slot(rect, rect.right, { afterTabId: last?.element.dataset.tabId, islandId });
    }
  }

  const hitTab = hit?.closest('[data-tab-id]');
  const tabAtPoint =
    tabs.find(({ element, held }) => held && element === hitTab) ??
    tabs.find(({ layout }) => layout.right >= x);
  if (tabAtPoint) {
    const { element, layout: rect } = tabAtPoint;
    const id = element.dataset.tabId;
    const before = x < rect.left + rect.width / 2;
    return slot(rect, before ? rect.left : rect.right, {
      ...(before ? { beforeTabId: id } : { afterTabId: id }),
      islandId: element.closest<HTMLElement>('[data-island-id]')?.dataset.islandId,
    });
  }
  const last = strip.lastElementChild;
  const end = tabs.find(({ element }) => element === last)?.layout ?? last?.getBoundingClientRect();
  return end && slot(end, end.right + 2);
}

function shiftNeighborTabs(
  tabs: TabPosition[],
  dragId: string,
  slot?: DropSlot,
): DropSlot | undefined {
  const source = tabs.find(({ element }) => element.dataset.tabId === dragId);
  const targetId = slot?.beforeTabId ?? slot?.afterTabId;
  const neighboring = source
    ? tabs.filter(
        ({ element }) =>
          element.parentElement === source.element.parentElement &&
          element.classList.contains('pinned') === source.element.classList.contains('pinned'),
      )
    : [];
  const from = source ? neighboring.indexOf(source) : -1;
  const target = neighboring.findIndex(({ element }) => element.dataset.tabId === targetId);
  const end =
    slot &&
    !targetId &&
    !slot.islandId &&
    source?.element.parentElement?.classList.contains('tab-strip') &&
    !source.element.classList.contains('pinned');
  const insertion = end ? neighboring.length : target + (slot?.afterTabId ? 1 : 0);
  const destination = insertion > from ? insertion - 1 : insertion;
  const canShift = source && from >= 0 && (target >= 0 || end);
  const shift = canShift
    ? source.layout.width +
      (Number.parseFloat(getComputedStyle(source.element.parentElement!).columnGap) || 0)
    : 0;
  const moved = new Map<HTMLElement, number>();
  if (canShift && destination < from) {
    for (const { element } of neighboring.slice(destination, from)) moved.set(element, shift);
  } else if (canShift && destination > from) {
    for (const { element } of neighboring.slice(from + 1, destination + 1))
      moved.set(element, -shift);
  }
  for (const { element } of tabs) {
    const offset = moved.get(element);
    if (offset) {
      const value = `${offset}px`;
      if (element.style.getPropertyValue(tabShift) !== value)
        element.style.setProperty(tabShift, value);
    } else if (element.style.getPropertyValue(tabShift)) {
      element.style.removeProperty(tabShift);
    }
  }
  if (slot && moved.size && destination > from) {
    const targetBounds = neighboring[destination]?.layout;
    if (targetBounds) return { ...slot, x: targetBounds.right - shift };
  }
  return slot;
}

export function useTabDrag(
  privateMode: boolean | undefined,
  order: string,
  activate: (tabId: string) => void,
) {
  const gesture = useRef<TabDrag | null>(null);
  const suppressClick = useRef<string | null>(null);
  const pendingLanding = useRef<TabLanding | null>(null);
  const landingAnimations = useRef(new Map<HTMLElement, Animation>());
  const [preview, setPreview] = useState<TabDragPreview>();
  const [active, setActive] = useState(false);

  const previewAt = (drag: TabDrag, slot?: DropSlot): TabDragPreview => ({
    tabId: drag.tabId,
    x: drag.point.x - drag.offset.x,
    y: drag.point.y - drag.offset.y,
    width: drag.width,
    height: drag.height,
    compact: drag.compact,
    slot,
  });

  const paint = (drag: TabDrag) => {
    const positions = tabPositions(drag.viewport, drag.interrupted);
    const slot = shiftNeighborTabs(
      positions,
      drag.tabId,
      tabDropSlot(drag.viewport, positions, drag.point),
    );
    if (slot) {
      const bounds = drag.viewport.getBoundingClientRect();
      slot.x = Math.max(bounds.left + 2, Math.min(bounds.right - 2, slot.x));
    }
    setPreview(previewAt(drag, slot));
    drag.dirty = false;
  };

  const clearShifts = (viewport: HTMLElement) => {
    for (const element of viewport.querySelectorAll<HTMLElement>('[data-tab-id]')) {
      element.style.removeProperty(tabShift);
    }
  };

  const resumeLanding = (drag: TabDrag) => {
    for (const animation of drag.interrupted.values()) {
      if (animation.playState !== 'idle') animation.play();
    }
  };

  const cancelLandingAnimations = () => {
    for (const [element, animation] of landingAnimations.current) {
      animation.cancel();
      element.removeAttribute('data-settling-tab');
    }
    landingAnimations.current.clear();
  };

  const land = ({ tabId, viewport, before }: TabLanding) => {
    pendingLanding.current = null;
    // Measure the real new layout after removing temporary drag offsets, then
    // animate from the positions the user was already seeing.
    viewport.setAttribute('data-tab-landing', '');
    clearShifts(viewport);
    cancelLandingAnimations();
    const style = getComputedStyle(viewport);
    const duration = Number.parseFloat(style.getPropertyValue('--motion-duration-normal'));
    if (duration > 0) {
      for (const element of viewport.querySelectorAll<HTMLElement>('[data-tab-id]')) {
        const previous = before.get(element.dataset.tabId!);
        if (!previous) continue;
        const bounds = element.getBoundingClientRect();
        const x = previous.x - bounds.left;
        const y = previous.y - bounds.top;
        if (Math.abs(x) < 1 && Math.abs(y) < 1) continue;
        element.toggleAttribute('data-settling-tab', element.dataset.tabId === tabId);
        const animation = element.animate(
          [{ translate: `${x}px ${y}px` }, { translate: '0px 0px' }],
          { duration, easing: style.getPropertyValue('--motion-ease-standard').trim() },
        );
        landingAnimations.current.set(element, animation);
        const forget = () => {
          if (landingAnimations.current.get(element) === animation) {
            landingAnimations.current.delete(element);
            element.removeAttribute('data-settling-tab');
          }
        };
        animation.onfinish = forget;
        animation.oncancel = forget;
      }
    } else {
      // Flush the layout change with transitions disabled even when no settle animation plays.
      viewport.getBoundingClientRect();
    }
    viewport.removeAttribute('data-tab-landing');
    setPreview(undefined);
  };

  useLayoutEffect(() => {
    const landing = pendingLanding.current;
    if (landing && order !== landing.order) land(landing);
  }, [order]);

  const stop = (drag: TabDrag) => {
    gesture.current = null;
    if (drag.frame !== undefined) cancelAnimationFrame(drag.frame);
    if (drag.button.hasPointerCapture(drag.pointerId)) {
      drag.button.releasePointerCapture(drag.pointerId);
    }
    suppressClick.current = drag.tabId;
    window.setTimeout(() => {
      if (suppressClick.current === drag.tabId) suppressClick.current = null;
    }, 0);
    setActive(false);
  };

  const scroll = (drag: TabDrag) => {
    if (gesture.current !== drag || drag.cancelled) return;
    const bounds = drag.viewport.getBoundingClientRect();
    const { x, y } = drag.point;
    if (y >= bounds.top && y < bounds.bottom && x >= bounds.left && x < bounds.right) {
      const left = Math.max(0, scrollEdge - (x - bounds.left));
      const right = Math.max(0, scrollEdge - (bounds.right - x));
      const previous = drag.viewport.scrollLeft;
      drag.viewport.scrollLeft += (right - left) / 3;
      if (drag.viewport.scrollLeft !== previous) drag.dirty = true;
    }
    if (drag.dirty) paint(drag);
    drag.frame = requestAnimationFrame(() => scroll(drag));
  };

  const move = useEffectEvent((event: PointerEvent) => {
    const drag = gesture.current;
    if (!drag || drag.cancelled || drag.pointerId !== event.pointerId || !(event.buttons & 1))
      return;
    // Resizing the native chrome view can clear Chromium's capture. Continue tracking
    // from the trusted window and pick the capture back up on the next held move.
    if (!drag.button.hasPointerCapture(drag.pointerId))
      drag.button.setPointerCapture(drag.pointerId);
    drag.point = { x: event.clientX, y: event.clientY };
    drag.dirty = true;
    if (!drag.started) {
      if (Math.hypot(drag.point.x - drag.start.x, drag.point.y - drag.start.y) < dragThreshold)
        return;
      drag.started = true;
      const source = drag.button.closest<HTMLElement>('[data-tab-id]');
      if (source) {
        drag.interrupted.get(source)?.cancel();
        drag.interrupted.delete(source);
      }
      setActive(true);
      paint(drag);
      drag.frame = requestAnimationFrame(() => scroll(drag));
    }
    event.preventDefault();
  });

  const finish = useEffectEvent((event: PointerEvent) => {
    const drag = gesture.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    stop(drag);
    if (drag.cancelled) return;
    if (!drag.started) {
      resumeLanding(drag);
      activate(drag.tabId);
      return;
    }
    event.preventDefault();
    drag.point = { x: event.clientX, y: event.clientY };
    const positions = tabPositions(drag.viewport, drag.interrupted);
    const slot = tabDropSlot(drag.viewport, positions, drag.point);
    if (!slot) {
      resumeLanding(drag);
      clearShifts(drag.viewport);
      setPreview(undefined);
      if (!privateMode) {
        void window.browser
          .updateBrowserExperience({
            type: 'tab-new-window',
            tabId: drag.tabId,
            dropPoint: { x: event.screenX, y: event.screenY },
          })
          .catch(() => undefined);
      }
      return;
    }

    const before = new Map(
      positions.map(({ element, visual }) => [
        element.dataset.tabId!,
        { x: visual.left, y: visual.top },
      ]),
    );
    const released = previewAt(drag);
    before.set(drag.tabId, { x: released.x, y: released.y });
    const landing = {
      tabId: drag.tabId,
      viewport: drag.viewport,
      before,
      order,
    } satisfies TabLanding;
    if (slot.beforeTabId === drag.tabId || slot.afterTabId === drag.tabId) {
      land(landing);
      return;
    }
    pendingLanding.current = landing;
    setPreview(released);
    const acknowledge = () => {
      requestAnimationFrame(() => {
        if (pendingLanding.current !== landing) return;
        land(landing);
      });
    };
    void window.browser
      .updateBrowserExperience({
        type: 'tab-reorder',
        tabId: drag.tabId,
        beforeTabId: slot.beforeTabId,
        afterTabId: slot.afterTabId,
        islandId: slot.islandId,
      })
      .then(acknowledge, acknowledge);
  });

  const cancel = useEffectEvent((event: PointerEvent) => {
    const drag = gesture.current;
    if (!drag || drag.pointerId !== event.pointerId) return;
    stop(drag);
    resumeLanding(drag);
    clearShifts(drag.viewport);
    setPreview(undefined);
  });

  useEffect(() => {
    const motionPreference = window.matchMedia?.('(prefers-reduced-motion: reduce)');
    const reduceMotion = () => {
      if (!motionPreference?.matches) return;
      cancelLandingAnimations();
    };
    const cancelWithEscape = (event: KeyboardEvent) => {
      const drag = gesture.current;
      if (event.key !== 'Escape' || !drag) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      drag.cancelled = true;
      if (drag.frame !== undefined) cancelAnimationFrame(drag.frame);
      resumeLanding(drag);
      clearShifts(drag.viewport);
      setActive(false);
      setPreview(undefined);
    };
    window.addEventListener('pointermove', move, true);
    window.addEventListener('pointerup', finish, true);
    window.addEventListener('pointercancel', cancel, true);
    window.addEventListener('keydown', cancelWithEscape, true);
    motionPreference?.addEventListener('change', reduceMotion);
    return () => {
      window.removeEventListener('pointermove', move, true);
      window.removeEventListener('pointerup', finish, true);
      window.removeEventListener('pointercancel', cancel, true);
      window.removeEventListener('keydown', cancelWithEscape, true);
      motionPreference?.removeEventListener('change', reduceMotion);
      if (gesture.current?.frame !== undefined) cancelAnimationFrame(gesture.current.frame);
      cancelLandingAnimations();
    };
  }, []);

  return {
    preview,
    active,
    start(tabId: string, event: ReactPointerEvent<HTMLElement>) {
      if (event.button !== 0 || !event.isPrimary) return;
      if (gesture.current) {
        resumeLanding(gesture.current);
        clearShifts(gesture.current.viewport);
        stop(gesture.current);
        setPreview(undefined);
      }
      if (pendingLanding.current) land(pendingLanding.current);
      const button = event.currentTarget;
      const tab = button.closest<HTMLElement>('[data-tab-id]');
      const viewport = button.closest<HTMLElement>('.tab-scroll-viewport');
      if (!tab || !viewport) return;
      const rect = tab.getBoundingClientRect();
      const title = tab.querySelector('.tab-title');
      const interrupted = new Map(landingAnimations.current);
      for (const animation of interrupted.values()) animation.pause();
      const point = { x: event.clientX, y: event.clientY };
      gesture.current = {
        tabId,
        pointerId: event.pointerId,
        button,
        viewport,
        start: point,
        point,
        offset: { x: point.x - rect.left, y: point.y - rect.top },
        width: rect.width,
        height: rect.height,
        compact: !title || getComputedStyle(title).display === 'none',
        interrupted,
        started: false,
      };
      button.setPointerCapture(event.pointerId);
    },
    activate(tabId: string) {
      if (suppressClick.current !== tabId) activate(tabId);
    },
  };
}
