import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { describe, expect, it } from 'vitest';

import {
  SIDEBAR_PANEL_MAX_WIDTH,
  SIDEBAR_PANEL_MIN_WIDTH,
  clampSidebarPanelWidth,
} from '../../shared/ipc';
import { MINIMUM_PINNED_PAGE_WIDTH, resolveSidebarLayout } from '../../shared/sidebar-layout';

const sidebar = readFileSync(
  join(import.meta.dirname, '../../renderer/src/BrowserSidebar.tsx'),
  'utf8',
);
const browserWindow = readFileSync(join(import.meta.dirname, '../browser-window.ts'), 'utf8');

describe('sidebar panel resize', () => {
  it('clamps both drag previews and persisted widths to the supported range', () => {
    expect(clampSidebarPanelWidth(120)).toBe(SIDEBAR_PANEL_MIN_WIDTH);
    expect(clampSidebarPanelWidth(480.4)).toBe(480);
    expect(clampSidebarPanelWidth(900)).toBe(SIDEBAR_PANEL_MAX_WIDTH);
  });

  it('uses a draggable accessible separator instead of narrow/wide buttons', () => {
    expect(sidebar).toContain('role="separator"');
    expect(sidebar).toContain('onPointerDown');
    expect(sidebar).toContain('onPointerMove');
    expect(sidebar).toContain('ArrowLeft: panelWidth - 20');
    expect(sidebar).not.toContain('aria-label="Narrower sidebar panel"');
    expect(sidebar).not.toContain('aria-label="Wider sidebar panel"');
  });

  it('pins exactly at the minimum page width and falls back without changing the saved width', () => {
    const rail = 52;
    const requested = 390;
    const threshold = rail + requested + MINIMUM_PINNED_PAGE_WIDTH;
    expect(resolveSidebarLayout(threshold, rail, requested, 'pinned')).toMatchObject({
      panelWidth: requested,
      pageLeft: rail + requested,
      pageWidth: MINIMUM_PINNED_PAGE_WIDTH,
    });
    expect(resolveSidebarLayout(threshold - 1, rail, requested, 'pinned')).toMatchObject({
      panelWidth: requested,
      pageLeft: rail,
      pageWidth: threshold - 1 - rail,
    });
    expect(resolveSidebarLayout(720, rail, SIDEBAR_PANEL_MAX_WIDTH, 'pinned')).toEqual({
      panelMaxWidth: 604,
      panelWidth: 604,
      pageLeft: rail,
      pageWidth: 668,
    });
  });

  it('composites the resize surface above untrusted sidebar content', () => {
    expect(browserWindow).toContain("withSurface(trustedUIBaseURL, 'sidebar-resize')");
    expect(browserWindow).toContain('this.sidebarApps.raise();');
    expect(browserWindow).toContain('addChildView(this.sidebarResizeView)');
    expect(browserWindow.indexOf('this.sidebarApps.raise();')).toBeLessThan(
      browserWindow.lastIndexOf('addChildView(this.sidebarResizeView)'),
    );
  });
});
