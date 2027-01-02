import { type FormEvent, useCallback, useEffect, useState } from 'react';
import './App.css';
import {
  type DecisionMetadata,
  fetchHealth,
  type HealthResponse,
  requestRoutedQuestion,
  type RoutedQuestionResponse,
  sendFeedback,
  translateTextBatch,
} from './api/fairpathClient';

const DEFAULT_API_URL = 'http://localhost:8000';

const LANGUAGE_OPTIONS = [
  { value: '', label: 'Auto-detect' },
  { value: 'zh', label: 'Chinese (zh)' },
  { value: 'es', label: 'Spanish (es)' },
  { value: 'th', label: 'Thai (th)' },
  { value: 'bn', label: 'Bengali (bn)' },
  { value: 'sw', label: 'Swahili (sw)' },
  { value: 'te', label: 'Telugu (te)' },
  { value: 'fr', label: 'French (fr)' },
  { value: 'de', label: 'German (de)' },
  { value: 'ja', label: 'Japanese (ja)' },
  { value: 'hi', label: 'Hindi (hi)' },
  { value: 'ar', label: 'Arabic (ar)' },
  { value: 'ru', label: 'Russian (ru)' },
  { value: 'en', label: 'English (en)' },
];

const TASK_OPTIONS = [
  'other',
  'math',
  'mgsm_math',
  'biology',
  'business',
  'chemistry',
  'computer_science',
  'economics',
  'engineering',
  'health',
  'history',
  'law',
  'philosophy',
  'physics',
  'psychology',
];

const SITE_LABELS: Record<string, string> = {
  gemini: 'Gemini',
  deepseek: 'DeepSeek',
  chatgpt: 'ChatGPT',
  claude: 'Claude',
};

const TIER_LABELS: Record<number, string> = {
  5: 'Tier 5 (high-resource)',
  4: 'Tier 4 (mid-high)',
  3: 'Tier 3 (rising star)',
  2: 'Tier 2 (hopeful)',
  1: 'Tier 1 (low-resource)',
  0: 'Tier 0 (very low-resource)',
};

/* Uniform 16px, 1.5px-stroke line icons */
function IconRoute() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <circle cx="3.5" cy="12" r="1.75" />
      <circle cx="12.5" cy="4" r="1.75" />
      <path d="M5.25 12H8.5a2.5 2.5 0 0 0 0-5h-1a2.5 2.5 0 0 1 0-5h3.25" />
    </svg>
  );
}

function IconSettings() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <circle cx="12" cy="12" r="3" />
      <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z" />
    </svg>
  );
}

function IconRefresh() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M21 12a9 9 0 1 1-2.64-6.36" />
      <path d="M21 3v6h-6" />
    </svg>
  );
}

function IconThumbUp() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M7 10v12" />
      <path d="M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z" />
    </svg>
  );
}

function IconChevron({ open }: { open: boolean }) {
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      style={{
        transform: open ? 'rotate(180deg)' : 'rotate(0deg)',
        transition: 'transform 140ms cubic-bezier(0.2, 0, 0, 1)',
      }}
      aria-hidden="true"
    >
      <path d="m6 9 6 6 6-6" />
    </svg>
  );
}

function IconThumbDown() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M17 14V2" />
      <path d="M9 18.12 10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H20a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2h-2.76a2 2 0 0 0-1.79 1.11L12 22a3.13 3.13 0 0 1-3-3.88Z" />
    </svg>
  );
}

function buildDecisionInsights(d: DecisionMetadata): string[] {
  const points: string[] = [];
  const deltaPPct = d.delta_p * 100;
  const costDiffUsd = d.delta_cost_usd;
  const tokNativeIn = d.estimated_tokens.native.input;
  const tokPivotIn = d.estimated_tokens.pivot.input;
  const inTokChangePct = tokNativeIn > 0 ? ((tokPivotIn - tokNativeIn) / tokNativeIn) * 100 : 0;

  if (d.route === 'pivot') {
    points.push(
      `English pivot cleared friction threshold τ = ${d.tau.toFixed(2)} (ΔEU ${d.delta_eu >= 0 ? '+' : ''}${d.delta_eu.toFixed(4)} at λ = ${d.lambda}).`
    );
  } else if (d.suppressed_by_friction) {
    points.push(
      `Native is good to go: pivot's edge (ΔEU +${d.delta_eu.toFixed(4)}) stayed below your friction threshold τ = ${d.tau.toFixed(2)}.`
    );
  } else {
    points.push(
      `Native won on relative expected utility (ΔEU ${d.delta_eu.toFixed(4)} <= τ = ${d.tau.toFixed(2)} at λ = ${d.lambda}).`
    );
  }

  if (Math.abs(deltaPPct) >= 0.5) {
    const better = deltaPPct > 0 ? 'English pivot' : 'Native';
    points.push(
      `${better} leads on predicted accuracy lift (Δp ${deltaPPct >= 0 ? '+' : ''}${deltaPPct.toFixed(1)}%, pivot win share ${(d.p_pivot_given_disagree * 100).toFixed(1)}% when routes disagree).`
    );
  } else {
    points.push(
      `Predicted accuracy is nearly tied (Δp ${deltaPPct >= 0 ? '+' : ''}${deltaPPct.toFixed(1)}%, tie probability ${(d.relative_probabilities.tie * 100).toFixed(1)}%), so token cost decides.`
    );
  }

  if (costDiffUsd < 0) {
    points.push(
      `Pivoting reduces estimated input tokens by ${Math.abs(inTokChangePct).toFixed(0)}% (${Math.round(tokNativeIn)} to ${Math.round(tokPivotIn)} tokens), saving $${Math.abs(costDiffUsd).toFixed(6)} per query.`
    );
  } else if (costDiffUsd > 0) {
    points.push(
      `Native is cheaper by $${costDiffUsd.toFixed(6)} per query (${Math.round(tokNativeIn)} vs ${Math.round(tokPivotIn)} input tokens).`
    );
  }

  const tierDesc = TIER_LABELS[d.features.language_tier] ?? `Tier ${d.features.language_tier}`;
  const syntax: string[] = [];
  if (d.features.latex_density > 0.02) syntax.push(`LaTeX ${(d.features.latex_density * 100).toFixed(1)}%`);
  if (d.features.math_symbol_density > 0.02) syntax.push(`Math ${(d.features.math_symbol_density * 100).toFixed(1)}%`);
  if (d.features.code_density > 0.03) syntax.push(`Code ${(d.features.code_density * 100).toFixed(1)}%`);

  points.push(
    `Language profile: ${d.language.toUpperCase()}, ${d.features.script}, ${tierDesc}${syntax.length ? `; ${syntax.join(', ')}` : ''}.`
  );

  return points;
}

function App() {
  const [apiBaseUrl, setApiBaseUrl] = useState(DEFAULT_API_URL);
  const [showSettings, setShowSettings] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [activeSite, setActiveSite] = useState<string | null>(null);
  const [question, setQuestion] = useState('');
  const [model, setModel] = useState('gemini/gemini-3.5-flash-lite');
  const [language, setLanguage] = useState('');
  const [taskType, setTaskType] = useState('other');
  const [lam, setLam] = useState(500);
  const [tau, setTau] = useState(0.05);

  const [loading, setLoading] = useState(false);
  const [translatingResp, setTranslatingResp] = useState(false);
  const [responseTranslated, setResponseTranslated] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [result, setResult] = useState<RoutedQuestionResponse | null>(null);
  const [showInsights, setShowInsights] = useState(false);
  const [feedbackSent, setFeedbackSent] = useState<string | null>(null);

  useEffect(() => {
    if (typeof chrome !== 'undefined' && chrome.storage?.local) {
      chrome.storage.local.get(['fairpath_api_url', 'fairpath_lam', 'fairpath_tau', 'fairpath_model']).then((s) => {
        if (typeof s.fairpath_api_url === 'string' && s.fairpath_api_url) setApiBaseUrl(s.fairpath_api_url);
        if (typeof s.fairpath_lam === 'number') setLam(s.fairpath_lam);
        if (typeof s.fairpath_tau === 'number') setTau(s.fairpath_tau);
        if (typeof s.fairpath_model === 'string' && s.fairpath_model) setModel(s.fairpath_model);
      });
    }
  }, []);

  const checkApiHealth = useCallback(async (url: string) => {
    try {
      const h = await fetchHealth(url);
      setHealth(h);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : 'API unreachable');
    }
  }, []);

  useEffect(() => {
    checkApiHealth(apiBaseUrl);
  }, [apiBaseUrl, checkApiHealth]);

  const detectSiteFromUrl = (url?: string): string | null => {
    if (!url) return null;
    try {
      const host = new URL(url).hostname.toLowerCase();
      if (host.includes('gemini.google.com')) return 'gemini';
      if (host.includes('deepseek.com')) return 'deepseek';
      if (host.includes('chatgpt.com') || host.includes('chat.openai.com')) return 'chatgpt';
      if (host.includes('claude.ai')) return 'claude';
    } catch {
      return null;
    }
    return null;
  };

  const syncActiveTab = useCallback(async (silent = false) => {
    if (!silent) {
      setError(null);
      setStatusMsg(null);
    }
    if (typeof chrome === 'undefined' || !chrome.tabs?.query) {
      if (!silent) setError('Chrome tabs API unavailable outside extension context');
      return;
    }
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab?.id) {
        setActiveSite(null);
        if (!silent) setError('No active browser tab found');
        return;
      }

      // Immediately reflect site from tab.url before typing or content script response
      const urlSite = detectSiteFromUrl(tab.url);
      setActiveSite(urlSite);
      setResponseTranslated(false);

      if (!urlSite) {
        if (!silent) setError('Open Gemini, DeepSeek, ChatGPT, or Claude to read composer text');
        return;
      }

      const resp = await chrome.tabs.sendMessage(tab.id, { type: 'GET_COMPOSER_TEXT' });
      if (!resp?.ok) {
        if (!silent) setError(resp?.error || 'Could not read composer text');
        return;
      }
      setActiveSite(resp.site);
      if (resp.text) {
        setQuestion(resp.text);
        if (!silent) setStatusMsg(`Read ${resp.text.length} chars from ${SITE_LABELS[resp.site] || resp.site}`);
      } else if (!silent) {
        setStatusMsg(`Connected to ${SITE_LABELS[resp.site] || resp.site}, composer empty`);
      }
    } catch {
      if (!silent) setError('Could not reach page script. Reload the chat tab after installing FairPath');
    }
  }, []);

  const readFromActiveTab = useCallback(() => syncActiveTab(false), [syncActiveTab]);

  useEffect(() => {
    syncActiveTab(true);
    if (typeof chrome === 'undefined') return;

    const msgListener = (message: { type?: string; site?: string; text?: string }) => {
      if (message?.type === 'COMPOSER_TEXT_UPDATED') {
        if (message.site) setActiveSite(message.site);
        if (typeof message.text === 'string') setQuestion(message.text);
      }
    };
    const onTabActivated = () => {
      syncActiveTab(true);
    };
    const onTabUpdated = (_tabId: number, changeInfo: { status?: string; url?: string }) => {
      if (changeInfo.status === 'complete' || changeInfo.url) {
        syncActiveTab(true);
      }
    };

    chrome.runtime?.onMessage?.addListener(msgListener);
    chrome.tabs?.onActivated?.addListener(onTabActivated);
    chrome.tabs?.onUpdated?.addListener(onTabUpdated);
    return () => {
      chrome.runtime?.onMessage?.removeListener(msgListener);
      chrome.tabs?.onActivated?.removeListener(onTabActivated);
      chrome.tabs?.onUpdated?.removeListener(onTabUpdated);
    };
  }, [syncActiveTab]);

  const handleAnalyzeAndRoute = async (e: FormEvent) => {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) {
      setError('Enter a question or read one from the active chat first');
      return;
    }
    setLoading(true);
    setError(null);
    setStatusMsg(null);
    setFeedbackSent(null);
    try {
      const resp = await requestRoutedQuestion(apiBaseUrl, {
        q: trimmed,
        language: language || null,
        model,
        task_type: taskType,
        lam,
        tau,
      });
      setResult(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to route question');
    } finally {
      setLoading(false);
    }
  };

  const handleInsertIntoChat = async (textToInsert: string) => {
    setError(null);
    if (typeof chrome === 'undefined' || !chrome.tabs?.query) return;
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab?.id) return;
      const resp = await chrome.tabs.sendMessage(tab.id, {
        type: 'INSERT_COMPOSER_TEXT',
        text: textToInsert,
      });
      if (resp?.ok) {
        setStatusMsg(`Inserted into ${SITE_LABELS[resp.site] || 'chat'} composer`);
      } else {
        setError(resp?.error || 'Failed to insert text into chat composer');
      }
    } catch {
      setError('Could not insert into chat tab. Reload the tab and try again');
    }
  };

  const handleCopy = async (textToCopy: string) => {
    try {
      await navigator.clipboard.writeText(textToCopy);
      setStatusMsg('Copied to clipboard');
    } catch {
      setError('Clipboard copy failed');
    }
  };

  const handleFeedback = async (helpful: boolean) => {
    if (!result) return;
    try {
      await sendFeedback(apiBaseUrl, {
        request_id: result.request_id,
        helpful,
        route_taken: result.decision.route,
      });
      setFeedbackSent(helpful ? 'Marked helpful' : 'Feedback recorded');
    } catch {
      setError('Could not record feedback');
    }
  };

  const handleTranslateLatestResponse = async () => {
    const targetLang = result?.decision.language || language;
    if (!targetLang || targetLang.toLowerCase() === 'en') {
      setError('Select or detect a non-English target language first');
      return;
    }
    if (typeof chrome === 'undefined' || !chrome.tabs?.query) {
      setError('Chrome tabs API unavailable outside extension context');
      return;
    }

    setTranslatingResp(true);
    setError(null);
    setStatusMsg(null);
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab?.id) throw new Error('No active browser tab found');

      const resp = await chrome.tabs.sendMessage(tab.id, { type: 'GET_LATEST_RESPONSE_NODES' });
      if (!resp?.ok || !Array.isArray(resp.texts) || resp.texts.length === 0) {
        throw new Error(resp?.error || 'No translatable text nodes found in latest response');
      }

      const translated = await translateTextBatch(apiBaseUrl, {
        texts: resp.texts,
        source_language: 'en',
        target_language: targetLang,
      });

      const applied = await chrome.tabs.sendMessage(tab.id, {
        type: 'APPLY_TRANSLATED_NODES',
        texts: translated.translated_texts,
      });
      if (!applied?.ok) {
        throw new Error(applied?.error || 'Failed to update response text nodes in page DOM');
      }

      setResponseTranslated(true);
      setStatusMsg(
        `Translated ${applied.updatedCount} text nodes to ${targetLang.toUpperCase()} (${translated.latency_seconds.translation.toFixed(2)}s)`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Back-translation failed');
    } finally {
      setTranslatingResp(false);
    }
  };

  const handleRestoreLatestResponse = async () => {
    if (typeof chrome === 'undefined' || !chrome.tabs?.query) return;
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab?.id) return;
      const res = await chrome.tabs.sendMessage(tab.id, { type: 'RESTORE_LATEST_RESPONSE' });
      if (res?.ok) {
        setResponseTranslated(false);
        setStatusMsg('Restored original assistant response');
      }
    } catch {
      setError('Could not restore original response');
    }
  };

  const saveSettings = (newUrl: string, newLam: number, newTau: number, newModel: string) => {
    if (typeof chrome !== 'undefined' && chrome.storage?.local) {
      chrome.storage.local.set({
        fairpath_api_url: newUrl,
        fairpath_lam: newLam,
        fairpath_tau: newTau,
        fairpath_model: newModel,
      });
    }
  };

  const availableModels =
    health?.available_models && health.available_models.length > 0
      ? health.available_models
      : ['gemini/gemini-3.5-flash-lite', 'openai/gpt-4o-mini', 'anthropic/claude-3-5-haiku'];

  const decision = result?.decision;
  const insights = decision ? buildDecisionInsights(decision) : [];

  return (
    <div className="fp-shell">
      <header className="fp-header">
        <div className="fp-brand">
          <span className="fp-mark">
            <IconRoute />
          </span>
          <h1 className="fp-title">FairPath</h1>
        </div>

        <div className="fp-header-meta">
          {activeSite && <span className="fp-site-tag">{SITE_LABELS[activeSite] || activeSite}</span>}
          <button
            type="button"
            className="fp-status-btn"
            onClick={() => checkApiHealth(apiBaseUrl)}
            title={healthError || 'Check FairPath API status'}
          >
            <span className={`fp-status-dot ${health?.model_loaded ? 'is-online' : ''}`} />
            {health?.model_loaded ? 'Online' : 'Offline'}
          </button>
          <button
            type="button"
            className="fp-icon-btn"
            aria-label="API settings"
            aria-expanded={showSettings}
            onClick={() => setShowSettings((v) => !v)}
          >
            <IconSettings />
          </button>
        </div>
      </header>

      {showSettings && (
        <section className="fp-panel">
          <label className="fp-label" htmlFor="api-url-input">
            API base URL
          </label>
          <div className="fp-row">
            <input
              id="api-url-input"
              className="fp-input"
              type="text"
              value={apiBaseUrl}
              onChange={(e) => {
                setApiBaseUrl(e.target.value);
                saveSettings(e.target.value, lam, tau, model);
              }}
              placeholder="http://localhost:8000"
            />
            <button
              type="button"
              className="fp-btn fp-btn-outline"
              onClick={() => checkApiHealth(apiBaseUrl)}
            >
              Check
            </button>
          </div>
        </section>
      )}

      <form className="fp-panel" onSubmit={handleAnalyzeAndRoute}>
        <div className="fp-panel-header">
          <h2 className="fp-heading">Composer prompt</h2>
          <button
            type="button"
            className="fp-btn fp-btn-outline fp-btn-compact"
            onClick={readFromActiveTab}
          >
            <IconRefresh />
            Read chat
          </button>
        </div>

        <textarea
          className="fp-textarea"
          rows={4}
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder="Type in Gemini, DeepSeek, ChatGPT, or Claude, or paste a prompt here"
        />

        <div className="fp-grid-2">
          <div>
            <label className="fp-label" htmlFor="model-select">
              Model pricing
            </label>
            <select
              id="model-select"
              className="fp-select"
              value={model}
              onChange={(e) => {
                setModel(e.target.value);
                saveSettings(apiBaseUrl, lam, tau, e.target.value);
              }}
            >
              {availableModels.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="fp-label" htmlFor="lang-select">
              Language
            </label>
            <select
              id="lang-select"
              className="fp-select"
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
            >
              {LANGUAGE_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="fp-grid-2">
          <div>
            <label className="fp-label" htmlFor="task-select">
              Domain
            </label>
            <select
              id="task-select"
              className="fp-select"
              value={taskType}
              onChange={(e) => setTaskType(e.target.value)}
            >
              {TASK_OPTIONS.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="fp-label" htmlFor="lam-slider">
              <span>Cost weight λ</span>
              <span className="fp-mono-num">{lam}</span>
            </label>
            <input
              id="lam-slider"
              className="fp-range"
              type="range"
              min={0}
              max={5000}
              step={50}
              value={lam}
              onChange={(e) => {
                const v = Number(e.target.value);
                setLam(v);
                saveSettings(apiBaseUrl, v, tau, model);
              }}
            />
          </div>
        </div>

        <div>
          <label className="fp-label" htmlFor="tau-slider">
            <span>Friction threshold τ (min ΔEU to pivot)</span>
            <span className="fp-mono-num">{tau.toFixed(2)}</span>
          </label>
          <input
            id="tau-slider"
            className="fp-range"
            type="range"
            min={0}
            max={0.2}
            step={0.01}
            value={tau}
            onChange={(e) => {
              const v = Number(e.target.value);
              setTau(v);
              saveSettings(apiBaseUrl, lam, v, model);
            }}
          />
        </div>

        <button
          type="submit"
          className="fp-btn fp-btn-primary fp-full"
          disabled={loading}
          aria-busy={loading}
        >
          {loading && <span className="fp-spinner" aria-hidden="true" />}
          {loading ? 'Routing prompt' : 'Route prompt'}
        </button>

        {error && <div className="fp-notice fp-notice-error">{error}</div>}
        {statusMsg && !error && <div className="fp-notice">{statusMsg}</div>}
      </form>

      {/* Back-translate latest assistant response in-place */}
      {activeSite && (
        <section className="fp-panel">
          <div className="fp-panel-header">
            <h2 className="fp-heading">Latest response</h2>
            <span className="fp-site-tag">
              Target: {(result?.decision.language || language || 'detect first').toUpperCase()}
            </span>
          </div>
          <div className="fp-row">
            <button
              type="button"
              className="fp-btn fp-btn-primary"
              style={{ flex: 1 }}
              disabled={translatingResp}
              aria-busy={translatingResp}
              onClick={handleTranslateLatestResponse}
            >
              {translatingResp && <span className="fp-spinner" aria-hidden="true" />}
              {translatingResp
                ? 'Translating response'
                : `Translate response to ${(result?.decision.language || language || 'native').toUpperCase()}`}
            </button>
            {responseTranslated && (
              <button
                type="button"
                className="fp-btn fp-btn-outline"
                onClick={handleRestoreLatestResponse}
              >
                Restore
              </button>
            )}
          </div>
        </section>
      )}

      {result && decision && (
        <>
          <section className="fp-decision">
            <div className="fp-decision-top">
              <div>
                <div className="fp-verdict-row">
                  <h2 className="fp-route-verdict">
                    {decision.route === 'pivot' ? 'Pivot to English' : 'Keep native'}
                  </h2>
                  {decision.pivot_recommended && (
                    <span className="fp-rec-badge">Pivot recommended</span>
                  )}
                  {decision.route === 'native' && (
                    <span className="fp-quiet-badge">Good to go</span>
                  )}
                </div>
                <div className="fp-route-signature">
                  <IconRoute />
                  <span>
                    {decision.route === 'pivot'
                      ? `${decision.language} -> en`
                      : `${decision.language} -> ${decision.language}`}
                  </span>
                </div>
              </div>
              <div className="fp-meta-stack">
                <span>~{Math.round(decision.relative_probabilities.tie * 100)}% chance both routes tie</span>
              </div>
            </div>

            <div className="fp-prompt-sheet">
              <div className="fp-prompt-sheet-label">
                {result.was_translated
                  ? `Translated prompt (${result.latency_seconds.translation.toFixed(2)}s)`
                  : 'Prompt unchanged'}
              </div>
              <div className="fp-prompt-sheet-text">{result.routed_question}</div>
            </div>

            <div className="fp-row">
              <button
                type="button"
                className="fp-btn fp-btn-bone"
                style={{ flex: 1 }}
                onClick={() => handleInsertIntoChat(result.routed_question)}
              >
                Insert into chat
              </button>
              <button
                type="button"
                className="fp-btn fp-btn-outline-bone"
                onClick={() => handleCopy(result.routed_question)}
              >
                Copy
              </button>
            </div>
          </section>

          <section className="fp-panel">
            <button
              type="button"
              className="fp-fold-trigger"
              aria-expanded={showInsights}
              onClick={() => setShowInsights((v) => !v)}
            >
              <span className="fp-heading">Why this decision</span>
              <IconChevron open={showInsights} />
            </button>

            {showInsights && (
              <div className="fp-fold-body">
                <ul className="fp-insight-list">
                  {insights.map((line, i) => (
                    <li key={i}>{line}</li>
                  ))}
                </ul>

                <div className="fp-subheading">Relative outcome share</div>
                <div className="fp-stacked-bar" role="img" aria-label="Relative outcome distribution">
                  <div
                    className="fp-seg-tie"
                    style={{ width: `${decision.relative_probabilities.tie * 100}%` }}
                    title={`Tie: ${(decision.relative_probabilities.tie * 100).toFixed(1)}%`}
                  />
                  <div
                    className="fp-seg-native"
                    style={{ width: `${decision.relative_probabilities.native_wins * 100}%` }}
                    title={`Native wins: ${(decision.relative_probabilities.native_wins * 100).toFixed(1)}%`}
                  />
                  <div
                    className="fp-seg-pivot"
                    style={{ width: `${decision.relative_probabilities.pivot_wins * 100}%` }}
                    title={`Pivot wins: ${(decision.relative_probabilities.pivot_wins * 100).toFixed(1)}%`}
                  />
                </div>

                <div className="fp-legend">
                  <span className="fp-legend-item">
                    <span className="fp-swatch fp-seg-tie" />
                    Tie {(decision.relative_probabilities.tie * 100).toFixed(1)}%
                  </span>
                  <span className="fp-legend-item">
                    <span className="fp-swatch fp-seg-native" />
                    Native {(decision.relative_probabilities.native_wins * 100).toFixed(1)}%
                  </span>
                  <span className="fp-legend-item">
                    <span className="fp-swatch fp-seg-pivot" />
                    Pivot {(decision.relative_probabilities.pivot_wins * 100).toFixed(1)}%
                  </span>
                </div>

                <div className="fp-compare">
                  <div className={`fp-stat ${decision.route === 'native' ? 'is-winner' : ''}`}>
                    <div className="fp-stat-label">Native</div>
                    <div className="fp-stat-figure">
                      {((1 - decision.p_pivot_given_disagree) * 100).toFixed(1)}%
                    </div>
                    <div className="fp-stat-meta">Win share on disagree</div>
                    <div className="fp-stat-meta">Cost ${decision.estimated_cost_usd.native.toFixed(6)}</div>
                    <div className="fp-stat-meta">
                      {Math.round(decision.estimated_tokens.native.input)} in /{' '}
                      {Math.round(decision.estimated_tokens.native.output)} out tok
                    </div>
                  </div>

                  <div className={`fp-stat ${decision.route === 'pivot' ? 'is-winner' : ''}`}>
                    <div className="fp-stat-label">English pivot</div>
                    <div className="fp-stat-figure">
                      {(decision.p_pivot_given_disagree * 100).toFixed(1)}%
                    </div>
                    <div className="fp-stat-meta">
                      Δp {decision.delta_p >= 0 ? '+' : ''}
                      {(decision.delta_p * 100).toFixed(2)}% · ΔEU {decision.delta_eu >= 0 ? '+' : ''}
                      {decision.delta_eu.toFixed(4)}
                    </div>
                    <div className="fp-stat-meta">Cost ${decision.estimated_cost_usd.pivot.toFixed(6)}</div>
                    <div className="fp-stat-meta">
                      {Math.round(decision.estimated_tokens.pivot.input)} in /{' '}
                      {Math.round(decision.estimated_tokens.pivot.output)} out tok
                    </div>
                  </div>
                </div>

                <div className="fp-signals">
                  <div className="fp-signal-item">
                    <span className="fp-signal-k">Length</span>
                    <span className="fp-signal-v">{decision.features.question_length} ch</span>
                  </div>
                  <div className="fp-signal-item">
                    <span className="fp-signal-k">Sentences</span>
                    <span className="fp-signal-v">{decision.features.sentence_count}</span>
                  </div>
                  <div className="fp-signal-item">
                    <span className="fp-signal-k">LaTeX</span>
                    <span className="fp-signal-v">{(decision.features.latex_density * 100).toFixed(1)}%</span>
                  </div>
                  <div className="fp-signal-item">
                    <span className="fp-signal-k">Math</span>
                    <span className="fp-signal-v">{(decision.features.math_symbol_density * 100).toFixed(1)}%</span>
                  </div>
                  <div className="fp-signal-item">
                    <span className="fp-signal-k">Digits</span>
                    <span className="fp-signal-v">{(decision.features.number_density * 100).toFixed(1)}%</span>
                  </div>
                  <div className="fp-signal-item">
                    <span className="fp-signal-k">Code</span>
                    <span className="fp-signal-v">{(decision.features.code_density * 100).toFixed(1)}%</span>
                  </div>
                </div>

                <div className="fp-feedback">
                  {feedbackSent ? (
                    <span>{feedbackSent}</span>
                  ) : (
                    <>
                      <span>Decision helpful?</span>
                      <div className="fp-row">
                        <button
                          type="button"
                          className="fp-btn fp-btn-outline fp-btn-compact"
                          onClick={() => handleFeedback(true)}
                        >
                          <IconThumbUp />
                          Yes
                        </button>
                        <button
                          type="button"
                          className="fp-btn fp-btn-outline fp-btn-compact"
                          onClick={() => handleFeedback(false)}
                        >
                          <IconThumbDown />
                          No
                        </button>
                      </div>
                    </>
                  )}
                </div>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}

export default App;
