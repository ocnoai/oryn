import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import { BrowserDataService } from '../data/browser-data-service';
import {
  clearOrdinaryRecentlyClosed,
  dataForWindow,
  WindowRegistryStore,
} from '../data/window-data';
import { dataForPrivateWindow } from '../data/private-window-data';
vi.mock('electron', () => ({ dialog: {}, shell: {} }));
describe('window-owned data', () => {
  it('shares profile bookmarks but keeps selected workspace, sidebar and restoration independent', () => {
    const root = mkdtempSync(join(tmpdir(), 'oryn-windows-'));
    try {
      const shared = new BrowserDataService(root);
      const registry = new WindowRegistryStore(root);
      const id = registry.add();
      const first = dataForWindow(shared, 'main');
      const second = dataForWindow(shared, id);
      const workspace = first.experience.createWorkspace('Second workspace');
      first.experience.setActiveWorkspace(workspace.workspaceId);
      expect(second.experience.read().activeWorkspaceId).not.toBe(workspace.workspaceId);
      first.experience.updateSidebar({ activeAppId: 'whatsapp' });
      expect(second.experience.read().sidebar.activeAppId).toBeNull();
      first.sessions.saveOpenTabs([{ url: 'https://one.example' }], 0);
      second.sessions.saveOpenTabs([{ url: 'https://two.example' }], 0);
      expect(first.sessions.getRestoreState().openTabs[0]?.url).toBe('https://one.example');
      expect(dataForWindow(shared, id).sessions.getRestoreState().openTabs[0]?.url).toBe(
        'https://two.example',
      );
      first.bookmarks.createBookmark('Shared', 'https://shared.example');
      expect(second.bookmarks.list()).toHaveLength(1);
      registry.remove(id);
      expect(registry.list()).toEqual(['main']);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('clears ordinary closures by close time across persisted windows and leaves private sessions isolated', () => {
    const root = mkdtempSync(join(tmpdir(), 'oryn-closures-'));
    try {
      const shared = new BrowserDataService(root);
      const registry = new WindowRegistryStore(shared.paths.browserCoreRoot);
      const secondId = registry.add();
      const first = dataForWindow(shared, 'main');
      const second = dataForWindow(shared, secondId);
      const privateWindow = dataForPrivateWindow(shared);
      const otherPrivateWindow = dataForPrivateWindow(shared);
      const cutOff = Date.parse('2026-12-01T10:00:00Z');
      const recent = { url: 'https://recent.example/', closedAt: new Date(cutOff).toISOString() };
      first.sessions.pushRecentlyClosed(recent);
      second.sessions.pushRecentlyClosed(recent);
      second.sessions.pushRecentlyClosed({ url: 'https://legacy.example/' });
      second.sessions.pushRecentlyClosed({
        url: 'https://old.example/',
        closedAt: '2026-12-01T09:00:00Z',
      });
      privateWindow.sessions.pushRecentlyClosed(recent);
      expect(otherPrivateWindow.sessions.listRecentlyClosed()).toEqual([]);
      expect(first.sessions.listRecentlyClosed()).toHaveLength(1);
      expect(second.sessions.listRecentlyClosed()).toHaveLength(3);

      registry.remove(secondId);
      clearOrdinaryRecentlyClosed(shared, cutOff);
      expect(first.sessions.listRecentlyClosed()).toEqual([]);
      const reopened = dataForWindow(new BrowserDataService(root), secondId);
      expect(reopened.sessions.listRecentlyClosed().map((entry) => entry.url)).toEqual([
        'https://old.example/',
        'https://legacy.example/',
      ]);
      clearOrdinaryRecentlyClosed(shared);
      expect(reopened.sessions.listRecentlyClosed()).toEqual([]);
      expect(privateWindow.sessions.listRecentlyClosed()).toMatchObject([recent]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
