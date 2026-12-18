// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';

import type { BrowserChromeLayout, BrowserReloadMode } from '../../shared/ipc';
import { BrowserChrome } from './BrowserChrome';

function renderBrowser() {
  const reload = vi.fn<(mode?: BrowserReloadMode) => Promise<void>>(async () => undefined);
  const setChromeLayout = vi.fn<(layout: BrowserChromeLayout) => Promise<void>>(
    async () => undefined,
  );
  const never = new Promise<never>(() => undefined);
  vi.stubGlobal(
    'browser',
    new Proxy(
      { reload, setChromeLayout },
      {
        get(target, property) {
          if (Reflect.has(target, property)) return Reflect.get(target, property);
          if (typeof property === 'string' && property.startsWith('on'))
            return () => () => undefined;
          return () => never;
        },
      },
    ),
  );
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
    },
  );
  render(<BrowserChrome />);
  return { reload, setChromeLayout, button: screen.getByRole('button', { name: 'Reload' }) };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it.each([
  [/^Normal Reload/u, 'normal'],
  [/^Hard Reload/u, 'hard'],
  [/^Empty Cache and Hard Reload/u, 'empty-cache'],
] as const)('opens the reload menu by default and dispatches %s', (name, mode) => {
  const { reload, setChromeLayout, button } = renderBrowser();

  fireEvent.contextMenu(button, { clientX: 120, clientY: 62 });
  const menu = screen.getByRole('menu', { name: 'Reload options' });
  expect(within(menu).getAllByRole('menuitem')).toHaveLength(3);
  expect(setChromeLayout).toHaveBeenLastCalledWith(expect.objectContaining({ coverWindow: true }));
  expect(reload).not.toHaveBeenCalled();

  fireEvent.click(within(menu).getByRole('menuitem', { name }));
  expect(reload).toHaveBeenCalledExactlyOnceWith(mode);
  expect(screen.queryByRole('menu', { name: 'Reload options' })).toBeNull();
  expect(setChromeLayout).toHaveBeenLastCalledWith(expect.objectContaining({ coverWindow: false }));
});

it('keeps primary click as normal reload and supports the keyboard context menu', () => {
  const { reload, button } = renderBrowser();
  fireEvent.click(button);
  expect(reload).toHaveBeenCalledExactlyOnceWith();

  button.focus();
  fireEvent.keyDown(button, { key: 'F10', shiftKey: true });
  const menu = screen.getByRole('menu', { name: 'Reload options' });
  const [normal, hard] = within(menu).getAllByRole('menuitem');
  expect(document.activeElement).toBe(normal);

  fireEvent.keyDown(normal!, { key: 'ArrowDown' });
  expect(document.activeElement).toBe(hard);
  fireEvent.keyDown(hard!, { key: 'Escape' });
  expect(screen.queryByRole('menu', { name: 'Reload options' })).toBeNull();
  expect(document.activeElement).toBe(button);
});
