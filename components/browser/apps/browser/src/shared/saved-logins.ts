export interface SavedLogin {
  id: string;
  origin: string;
  username: string;
}

export interface SavedLoginList {
  available: boolean;
  logins: SavedLogin[];
  reason?: 'unprovisioned';
}

export interface SaveSavedLogin {
  site: string;
  username: string;
  password: string;
  replaceId?: string;
}

export interface SavedLoginFillOptions {
  requestId: string;
  origin: string;
  logins: SavedLogin[];
}

export interface SavedLoginSaveOffer {
  id: string;
  tabId: string;
  origin: string;
  username: string;
}

export type SavedLoginSaveDecision = 'save' | 'dismiss';

export function normalizeSavedLoginOrigin(value: string): string | undefined {
  const site = value.trim();
  if (site.length > 2048 || !/^https:\/\//iu.test(site) || /[\s\\\p{Cc}]/u.test(site))
    return undefined;
  try {
    const url = new URL(site);
    if (url.protocol === 'https:' && url.hostname && !url.username && !url.password)
      return url.origin;
  } catch {
    return undefined;
  }
  return undefined;
}
