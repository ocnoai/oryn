import { SIDEBAR_PANEL_MAX_WIDTH } from './ipc';

export const MINIMUM_PINNED_PAGE_WIDTH = 480;
const overlayPageMargin = 64;

export function resolveSidebarLayout(
  width: number,
  railWidth: number,
  requestedPanelWidth: number,
  mode: 'pinned' | 'overlay',
) {
  const available = Math.max(0, width - railWidth);
  const panelMaxWidth = Math.min(
    SIDEBAR_PANEL_MAX_WIDTH,
    Math.max(0, available - overlayPageMargin),
  );
  const panelWidth = Math.min(requestedPanelWidth, panelMaxWidth);
  const pinnedWidth =
    mode === 'pinned' && available - requestedPanelWidth >= MINIMUM_PINNED_PAGE_WIDTH
      ? panelWidth
      : 0;
  return {
    panelWidth,
    panelMaxWidth,
    pageLeft: railWidth + pinnedWidth,
    pageWidth: available - pinnedWidth,
  };
}
