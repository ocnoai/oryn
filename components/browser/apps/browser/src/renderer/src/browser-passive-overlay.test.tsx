// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';

import type { LocalAIJobActivity, TrustedLocalAIJob, TrustedLocalAIOperation } from '../../shared/ipc';
import { BrowserPassiveOverlay } from './BrowserChrome';

const job: TrustedLocalAIJob = {
  jobId: 'job_publisher',
  sessionId: 'session_one',
  origin: 'https://publisher.test',
  role: 'chat',
  requestedModel: 'test/chat-model',
  resolvedModel: 'test/chat-model',
  substituted: false,
  state: 'loading',
  runner: 'mlx',
  backend: 'metal',
  cancellationRequested: false,
};

function renderOverlay(snapshot: Promise<LocalAIJobActivity>) {
  let onActivity: ((activity: LocalAIJobActivity) => void) | undefined;
  const unsubscribe = () => () => undefined;
  const setLayout = vi.fn();
  const getActivity = vi.fn(() => snapshot);
  const openChooser = vi.fn();
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
    },
  );
  vi.stubGlobal('browser', {
    getState: async () => ({ privateMode: false }),
    getLocalAIJobActivity: getActivity,
    onLocalAIJobActivityChanged: (listener: typeof onActivity) => {
      onActivity = listener;
      return () => {
        onActivity = undefined;
      };
    },
    onFindResult: unsubscribe,
    onHuggingFacePageActionDetails: unsubscribe,
    onStateChanged: unsubscribe,
    onOpenFind: unsubscribe,
    onModelOperationChanged: unsubscribe,
    setPassiveOverlayLayout: setLayout,
    openLocalAIOperationChooser: openChooser,
  });
  render(<BrowserPassiveOverlay />);
  return {
    getActivity,
    openChooser,
    setLayout,
    jobsChanged: (jobs: TrustedLocalAIJob[], operations?: TrustedLocalAIOperation[]) =>
      act(() =>
        onActivity?.({
          running: jobs.filter((job) => job.state !== 'queued').length,
          queued: jobs.filter((job) => job.state === 'queued').length,
          jobs,
          operations,
        }),
      ),
  };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it('offers a model change during and after a retryable operation without a permission prompt', async () => {
  const operation: TrustedLocalAIOperation = {
    id: 'operation',
    role: 'transcription',
    origin: job.origin,
    model: job.resolvedModel,
    status: 'running',
    available: true,
    switching: false,
    jobIds: [job.jobId],
  };
  const { jobsChanged, openChooser } = renderOverlay(Promise.resolve({
    running: 1, queued: 0, jobs: [job], operations: [operation],
  }));
  const change = await screen.findByRole('button', { name: /^Change model$/ });
  fireEvent.click(change);
  expect(openChooser).toHaveBeenCalledWith(operation.id);
  jobsChanged([], [{ ...operation, status: 'failed' }]);
  fireEvent.click(screen.getByRole('button', { name: 'Change model and rerun' }));
  expect(openChooser).toHaveBeenCalledTimes(2);
  expect(screen.getByRole('status').textContent).toBe('Local AI operation failed');
});

it('shows existing Local AI work in the bounded overlay and follows live job stages', async () => {
  const { jobsChanged, setLayout } = renderOverlay(
    Promise.resolve({
      running: 1,
      queued: 0,
      jobs: [job],
    }),
  );

  expect(await screen.findByText('Loading model into memory…')).toBeTruthy();
  expect(setLayout).toHaveBeenLastCalledWith(expect.objectContaining({ visible: true }));
  expect(screen.getByText('test/chat-model · https://publisher.test')).toBeTruthy();

  jobsChanged([{ ...job, state: 'streaming' }]);
  expect(screen.getByRole('status').textContent).toBe('Generating tokens…');

  jobsChanged([{ ...job, state: 'running', progressStage: 'transcribing', progress: 0.6 }]);
  expect(screen.getByRole('status').textContent).toBe('Transcribing…');
  expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('60');

  jobsChanged([]);
  expect(screen.queryByRole('status')).toBeNull();
  jobsChanged([{ ...job, jobId: 'job_next', state: 'running' }]);
  expect(screen.getByRole('status').textContent).toBe('Running model…');
  jobsChanged([]);
  expect((await screen.findByRole('status')).textContent).toContain('Local AI work finished');
  fireEvent.click(screen.getByRole('button', { name: 'Dismiss notification' }));
  expect(setLayout).toHaveBeenLastCalledWith(expect.objectContaining({ visible: false }));
});

it('keeps new job updates authoritative and can hide current jobs while work continues', async () => {
  let resolveSnapshot!: (activity: LocalAIJobActivity) => void;
  const { jobsChanged, setLayout, getActivity } = renderOverlay(
    new Promise((resolve) => {
      resolveSnapshot = resolve;
    }),
  );
  await vi.waitFor(() => expect(getActivity).toHaveBeenCalledOnce());

  jobsChanged([{ ...job, state: 'queued', queue: { position: 2, jobsAhead: 1, reason: 'busy' } }]);
  expect(screen.getByRole('status').textContent).toBe('Queued · Position 2');
  await act(async () => resolveSnapshot({ running: 0, queued: 0, jobs: [] }));
  expect(screen.getByRole('status').textContent).toBe('Queued · Position 2');

  fireEvent.click(screen.getByRole('button', { name: 'Hide Local AI progress' }));
  jobsChanged([{ ...job, state: 'streaming' }]);
  expect(screen.queryByRole('status')).toBeNull();
  expect(setLayout).toHaveBeenLastCalledWith(expect.objectContaining({ visible: false }));

  jobsChanged([{ ...job, jobId: 'job_next', state: 'loading' }]);
  expect(screen.getByRole('status').textContent).toBe('Loading model into memory…');
});
