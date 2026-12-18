import React from 'react';
import ReactDOM from 'react-dom/client';

import { applyThemeMode } from '@ocno/oryn-theme';

import { BrowserChrome, BrowserPassiveOverlay } from './BrowserChrome';
import { BrowserSidebar, BrowserSidebarResizeHandle } from './BrowserSidebar';
import type { BrowserWindowState } from '../../shared/ipc';
import './styles.css';

applyThemeMode('system');

function updateVisualAccessibility({ visualAccessibility }: BrowserWindowState) {
  const root = document.documentElement;
  root.toggleAttribute('data-increase-contrast', Boolean(visualAccessibility?.increaseContrast));
  root.toggleAttribute(
    'data-reduce-transparency',
    Boolean(visualAccessibility?.reduceTransparency),
  );
}

void window.browser.getState().then(updateVisualAccessibility);
window.browser.onStateChanged(updateVisualAccessibility);

const root = document.getElementById('root');
if (!root) {
  throw new Error('Browser chrome root was not found.');
}

const surface = new URLSearchParams(window.location.search).get('surface');

ReactDOM.createRoot(root).render(
  <React.StrictMode>
    {surface === 'sidebar' ? (
      <BrowserSidebar />
    ) : surface === 'sidebar-resize' ? (
      <BrowserSidebarResizeHandle />
    ) : surface === 'passive-overlay' ? (
      <BrowserPassiveOverlay />
    ) : (
      <BrowserChrome />
    )}
  </React.StrictMode>,
);
