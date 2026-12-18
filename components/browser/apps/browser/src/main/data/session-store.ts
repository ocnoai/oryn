import { createHash, randomUUID } from 'node:crypto';
import { JsonFileStore, isRecord } from './json-file-store';
import { isFaviconDataURL } from '../favicon';
import {
  ORYN_NEW_TAB_URL,
  isOrynNewTabURL,
  readOrynNetworkErrorURL,
} from '../../shared/browser-urls';
import type { RecentlyClosedTab } from '../../shared/ipc';

const MAX_RECENTLY_CLOSED = 25;

export interface RestorableTab {
  url: string;
  tabId?: string;
  title?: string;
  /** Cached image bytes for an open tab; never retained in recently closed history. */
  favicon?: string;
  workspaceId?: string;
  islandId?: string;
  pinned?: boolean;
  closedAt?: string;
}

interface BrowserSessionData {
  version: 1;
  openTabs: RestorableTab[];
  activeIndex: number;
  recentlyClosed: Array<RestorableTab & { closureId?: string }>;
}

export class BrowserSessionStore {
  private readonly store: JsonFileStore<BrowserSessionData>;

  constructor(filePath: string) {
    this.store = new JsonFileStore(
      filePath,
      () => ({ version: 1, openTabs: [], activeIndex: 0, recentlyClosed: [] }),
      isBrowserSessionData,
    );
  }

  getRestoreState(): Pick<BrowserSessionData, 'openTabs' | 'activeIndex'> {
    const { openTabs, activeIndex } = this.store.read();
    return { openTabs, activeIndex };
  }

  saveOpenTabs(openTabs: RestorableTab[], activeIndex: number, restoredClosureId?: string): void {
    const data = this.store.read();
    if (
      restoredClosureId === undefined &&
      JSON.stringify([data.openTabs, data.activeIndex]) === JSON.stringify([openTabs, activeIndex])
    )
      return;
    const recentlyClosed =
      restoredClosureId === undefined
        ? data.recentlyClosed
        : readRecentlyClosed(data).filter((entry) => entry.closureId !== restoredClosureId);
    this.store.write({ ...data, openTabs, activeIndex, recentlyClosed });
  }

  pushRecentlyClosed(tab: RestorableTab): void {
    const closed = toRecentlyClosed(tab, `closure_${randomUUID().replaceAll('-', '')}`);
    if (!closed) return;
    this.store.update((data) => ({
      ...data,
      recentlyClosed: [...readRecentlyClosed(data), closed].slice(-MAX_RECENTLY_CLOSED),
    }));
  }

  clearRecentlyClosed(since?: number): void {
    const data = this.store.read();
    if (!data.recentlyClosed.length) return;
    const recentlyClosed =
      since === undefined
        ? []
        : readRecentlyClosed(data).filter(
            ({ closedAt }) => !closedAt || Date.parse(closedAt) < since,
          );
    this.store.write({ ...data, recentlyClosed });
  }

  listRecentlyClosed(): RecentlyClosedTab[] {
    return readRecentlyClosed(this.store.read()).reverse();
  }
}

function readRecentlyClosed(data: BrowserSessionData): RecentlyClosedTab[] {
  return data.recentlyClosed
    .map((tab, index) => {
      // Include the original position so identical legacy close events receive different IDs.
      // The next mutation persists surviving IDs before entries can shift position.
      const closureId =
        tab.closureId ??
        `closure_${createHash('sha256')
          .update(JSON.stringify([index, tab.url, tab.title, tab.closedAt]))
          .digest('hex')}`;
      return toRecentlyClosed(tab, closureId);
    })
    .filter((entry) => entry !== undefined)
    .slice(-MAX_RECENTLY_CLOSED);
}

function toRecentlyClosed(tab: RestorableTab, closureId: string): RecentlyClosedTab | undefined {
  const destination = readOrynNetworkErrorURL(tab.url)?.url ?? tab.url;
  if (destination.length > 8192) return undefined;
  let url: URL;
  try {
    url = new URL(destination);
  } catch {
    return undefined;
  }
  const reopenable =
    url.protocol === 'http:' ||
    url.protocol === 'https:' ||
    (url.protocol === 'file:' && (!url.hostname || url.hostname === 'localhost')) ||
    url.href === 'about:blank' ||
    isOrynNewTabURL(url.href);
  if (!reopenable) return undefined;
  url.username = '';
  url.password = '';
  const { closedAt, workspaceId, islandId, pinned } = tab;
  return {
    closureId,
    url: isOrynNewTabURL(url.href) ? ORYN_NEW_TAB_URL : url.href,
    title: tab.title?.slice(0, 512),
    closedAt: closedAt && Number.isFinite(Date.parse(closedAt)) ? closedAt : undefined,
    workspaceId,
    islandId,
    pinned,
  };
}

function isBrowserSessionData(value: unknown): value is BrowserSessionData {
  return (
    isRecord(value) &&
    value.version === 1 &&
    Array.isArray(value.openTabs) &&
    value.openTabs.every(isRestorableTab) &&
    Number.isInteger(value.activeIndex) &&
    typeof value.activeIndex === 'number' &&
    Array.isArray(value.recentlyClosed) &&
    value.recentlyClosed.every(
      (tab) =>
        isRecord(tab) &&
        (tab.closureId === undefined ||
          (typeof tab.closureId === 'string' &&
            /^closure_(?:[a-f0-9]{32}|[a-f0-9]{64})$/u.test(tab.closureId))) &&
        isRestorableTab(tab),
    )
  );
}

function isRestorableTab(value: unknown): value is RestorableTab {
  return (
    isRecord(value) &&
    typeof value.url === 'string' &&
    (value.tabId === undefined || typeof value.tabId === 'string') &&
    (value.title === undefined || typeof value.title === 'string') &&
    (value.favicon === undefined || isFaviconDataURL(value.favicon)) &&
    (value.workspaceId === undefined || typeof value.workspaceId === 'string') &&
    (value.islandId === undefined || typeof value.islandId === 'string') &&
    (value.pinned === undefined || typeof value.pinned === 'boolean') &&
    (value.closedAt === undefined || typeof value.closedAt === 'string')
  );
}
