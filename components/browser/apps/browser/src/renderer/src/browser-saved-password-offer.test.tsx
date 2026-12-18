// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { TAB_SEARCH_SHORTCUT, type BrowserWindowState } from '../../shared/ipc';
import type { SavedLoginSaveOffer } from '../../shared/saved-logins';
import { BrowserChrome } from './BrowserChrome';
import { requestText } from './components/BrowserDialog';

const offer: SavedLoginSaveOffer = {
  id: 'opaque-offer',
  origin: 'https://accounts.example.test',
  tabId: 'publisher',
  username: 'test-publisher-account',
};

const windowState: BrowserWindowState = {
  activeTabId: offer.tabId,
  privateMode: false,
  engineState: 'starting',
  memoryPressure: 'normal',
  zoomFactor: 1,
  tabs: [
    {
      tabId: offer.tabId,
      webContentsId: 1,
      url: `${offer.origin}/`,
      title: 'Publisher',
      isLoading: false,
      canGoBack: false,
      canGoForward: false,
      pinned: false,
      workspaceId: 'workspace_default',
      connection: {
        state: 'secure',
        url: `${offer.origin}/`,
        certificates: [],
        chainIncludesRoot: false,
        issues: [],
      },
    },
  ],
  experience: {
    activeWorkspaceId: 'workspace_default',
    workspaces: [],
    islands: [],
    recentlyClosed: [],
    sidebar: {
      visible: true,
      width: 52,
      panelWidth: 390,
      panelMode: 'overlay',
      activeAppId: null,
      tools: [],
      apps: [],
    },
    tabSearchShortcut: TAB_SEARCH_SHORTCUT,
    autoGroupOpenerTabs: true,
  },
};

function renderBrowser() {
  let onState: (state: BrowserWindowState) => void = () => undefined;
  let onOffer: (offer: SavedLoginSaveOffer | null) => void = () => undefined;
  const respond = vi.fn<(id: string, decision: 'save' | 'dismiss') => Promise<void>>(
    async () => undefined,
  );
  const browser = {
    onStateChanged(listener: typeof onState) {
      onState = listener;
      return () => undefined;
    },
    onSavedLoginSaveOfferChanged(listener: typeof onOffer) {
      onOffer = listener;
      return () => undefined;
    },
    respondToSavedLoginSaveOffer: respond,
  };
  const never = new Promise<never>(() => undefined);
  vi.stubGlobal(
    'browser',
    new Proxy(browser, {
      get(target, property) {
        if (Reflect.has(target, property)) return Reflect.get(target, property);
        if (typeof property === 'string' && property.startsWith('on')) return () => () => undefined;
        return () => never;
      },
    }),
  );
  render(<BrowserChrome />);
  act(() => onState(windowState));
  return {
    respond,
    offer: (next: SavedLoginSaveOffer | null) => act(() => onOffer(next)),
    state: (next: Partial<BrowserWindowState>) => act(() => onState({ ...windowState, ...next })),
  };
}

beforeEach(() => {
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
    },
  );
  HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  HTMLDialogElement.prototype.close = function () {
    this.open = false;
  };
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it('shows site and account, gives Not now initial focus, and sends only the approved offer id', async () => {
  const browser = renderBrowser();
  browser.offer(offer);
  const dialog = within(screen.getByRole('dialog', { name: 'Save password?' }));
  expect(dialog.getByText(offer.origin)).toBeTruthy();
  expect(dialog.getByText(offer.username)).toBeTruthy();
  expect(dialog.queryByLabelText('Password')).toBeNull();
  expect(document.activeElement).toBe(dialog.getByRole('button', { name: 'Not now' }));
  expect(browser.respond).not.toHaveBeenCalled();

  await act(async () => fireEvent.click(dialog.getByRole('button', { name: 'Save' })));
  expect(browser.respond).toHaveBeenCalledExactlyOnceWith(offer.id, 'save');
  expect(screen.queryByRole('dialog', { name: 'Save password?' })).toBeNull();
});

it('waits for other trusted dialogs and never shows an offer in a private or unrelated tab', () => {
  const browser = renderBrowser();
  act(() => {
    void requestText('Rename workspace');
  });
  browser.offer(offer);
  expect(screen.getAllByRole('dialog')).toHaveLength(1);
  const renameDialog = screen.getByRole('dialog', { name: 'Rename workspace' });
  fireEvent(renameDialog, new Event('cancel', { cancelable: true }));

  browser.state({ activeTabId: 'different-tab' });
  expect(screen.queryByRole('dialog', { name: 'Save password?' })).toBeNull();
  browser.state({ tabs: [{ ...windowState.tabs[0]!, url: 'https://other.example.test/' }] });
  expect(screen.queryByRole('dialog', { name: 'Save password?' })).toBeNull();
  browser.state({ privateMode: true });
  expect(screen.queryByRole('dialog', { name: 'Save password?' })).toBeNull();
  browser.state({});
  fireEvent.click(screen.getByRole('button', { name: 'Not now' }));
  expect(browser.respond).toHaveBeenCalledExactlyOnceWith(offer.id, 'dismiss');
});

it('surfaces a Keychain failure even when main consumes the offer before replying', async () => {
  const browser = renderBrowser();
  let fail!: (reason: Error) => void;
  browser.respond.mockImplementationOnce(
    () =>
      new Promise<void>((_resolve, reject) => {
        fail = reject;
      }),
  );
  browser.offer(offer);
  fireEvent.click(screen.getByRole('button', { name: 'Save' }));
  browser.offer(null);
  const working = screen.getByRole<HTMLButtonElement>('button', { name: 'Saving…' });
  expect(working.disabled).toBe(true);

  await act(async () => fail(new Error('SAVED_LOGINS_UNAVAILABLE')));
  const failure = within(screen.getByRole('dialog', { name: 'Could not save password' }));
  expect(failure.getByRole('alert').textContent).toContain('Unlock your Mac');
  fireEvent.click(failure.getByRole('button', { name: 'Close' }));
  expect(screen.queryByRole('dialog', { name: 'Could not save password' })).toBeNull();
  expect(browser.respond).toHaveBeenCalledExactlyOnceWith(offer.id, 'save');
});
