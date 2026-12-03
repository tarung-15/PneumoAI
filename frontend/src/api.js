import { useEffect, useState } from 'react';

const base = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '');

export async function request(resource, options = {}) {
  let response;
  try {
    response = await fetch(base + '/' + resource + '/', {
      ...options, signal: options.signal
        ? AbortSignal.any([options.signal, AbortSignal.timeout(120000)])
        : AbortSignal.timeout(120000)
    });
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error('The research API could not be reached. Check the connection and retry.');
  }
  let data;
  try { data = await response.json(); }
  catch { throw new Error('The research API returned an unreadable response.'); }
  if (!response.ok) throw new Error(data.detail || 'The research service is unavailable.');
  return data;
}

export function useResource(resource) {
  const [attempt, setAttempt] = useState(0);
  const [state, setState] = useState({});
  useEffect(() => {
    const controller = new AbortController();
    setState({});
    request(resource, {signal: controller.signal}).then(
      data => { if (!controller.signal.aborted) setState({data}); },
      error => { if (!controller.signal.aborted) setState({error: error.message}); }
    );
    return () => controller.abort();
  }, [resource, attempt]);
  return {...state, retry: () => setAttempt(n => n + 1)};
}
