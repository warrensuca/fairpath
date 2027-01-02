export interface DecisionMetadata {
  route: 'native' | 'pivot';
  model_recommended_route: 'native' | 'pivot';
  pivot_recommended: boolean;
  suppressed_by_friction: boolean;
  route_overridden: boolean;
  delta_p: number;
  p_disagree: number;
  p_pivot_given_disagree: number;
  relative_probabilities: {
    tie: number;
    native_wins: number;
    pivot_wins: number;
  };
  delta_cost_usd: number;
  delta_eu: number;
  lambda: number;
  tau: number;
  language: string;
  language_auto_detected: boolean;
  model_id: string;
  estimated_tokens: {
    native: { input: number; output: number };
    pivot: { input: number; output: number };
  };
  estimated_cost_usd: {
    native: number;
    pivot: number;
    selected: number;
  };
  pricing_per_million_usd: {
    input: number;
    output: number;
    provider: string;
  };
  features: {
    language_tier: number;
    script: string;
    question_length: number;
    sentence_count: number;
    task_type: string;
    latex_density: number;
    math_symbol_density: number;
    number_density: number;
    code_density: number;
  };
}

export interface RoutedQuestionResponse {
  request_id: string;
  original_question: string;
  routed_question: string;
  was_translated: boolean;
  decision: DecisionMetadata;
  latency_seconds: {
    translation: number;
    wall_clock: number;
  };
  rate_limit: {
    limit: number;
    remaining: number;
    reset_seconds: number;
  };
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  translation_backend: string | null;
  available_models: string[];
}

export interface TranslateResponse {
  request_id: string;
  original_text: string;
  translated_text: string;
  source_language: string;
  language_auto_detected: boolean;
  target_language: string;
  translator: string;
  latency_seconds: {
    translation: number;
    wall_clock: number;
  };
}

async function getSessionId(): Promise<string> {
  if (typeof chrome !== 'undefined' && chrome.storage?.local) {
    const stored = await chrome.storage.local.get('fairpath_session_id');
    if (typeof stored.fairpath_session_id === 'string' && stored.fairpath_session_id) {
      return stored.fairpath_session_id;
    }
    const fresh = `ext-${crypto.randomUUID()}`;
    await chrome.storage.local.set({ fairpath_session_id: fresh });
    return fresh;
  }
  return 'ext-local-dev';
}

export async function fetchHealth(apiBaseUrl: string): Promise<HealthResponse> {
  const res = await fetch(`${apiBaseUrl.replace(/\/$/, '')}/health`);
  if (!res.ok) {
    throw new Error(`Health check failed (HTTP ${res.status})`);
  }
  return res.json();
}

export async function requestRoutedQuestion(
  apiBaseUrl: string,
  params: {
    q: string;
    language?: string | null;
    model: string;
    task_type: string;
    lam: number;
    tau: number;
  }
): Promise<RoutedQuestionResponse> {
  const sessionId = await getSessionId();
  const res = await fetch(`${apiBaseUrl.replace(/\/$/, '')}/routed_question`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Session-ID': sessionId,
    },
    body: JSON.stringify({
      q: params.q,
      language: params.language || null,
      model: params.model,
      task_type: params.task_type,
      lam: params.lam,
      tau: params.tau,
    }),
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = typeof errBody.detail === 'string' ? errBody.detail : JSON.stringify(errBody.detail);
    } catch {
      // keep status string
    }
    throw new Error(detail);
  }

  return res.json();
}

export async function sendFeedback(
  apiBaseUrl: string,
  payload: {
    request_id: string;
    helpful?: boolean;
    latency_issue?: boolean;
    route_taken: 'native' | 'pivot';
    preferred_route?: 'native' | 'pivot';
  }
): Promise<void> {
  const sessionId = await getSessionId();
  const res = await fetch(`${apiBaseUrl.replace(/\/$/, '')}/feedback`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Session-ID': sessionId,
    },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    throw new Error(`Feedback failed (HTTP ${res.status})`);
  }
}

export async function translateText(
  apiBaseUrl: string,
  params: {
    q: string;
    source_language?: string | null;
    target_language: string;
  }
): Promise<TranslateResponse> {
  const sessionId = await getSessionId();
  const res = await fetch(`${apiBaseUrl.replace(/\/$/, '')}/translate`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Session-ID': sessionId,
    },
    body: JSON.stringify({
      q: params.q,
      source_language: params.source_language || null,
      target_language: params.target_language,
    }),
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = typeof errBody.detail === 'string' ? errBody.detail : JSON.stringify(errBody.detail);
    } catch {
      // keep status string
    }
    throw new Error(detail);
  }

  return res.json();
}

export interface TranslateBatchResponse {
  request_id: string;
  translated_texts: string[];
  count: number;
  source_language: string;
  language_auto_detected: boolean;
  target_language: string;
  translator: string;
  latency_seconds: {
    translation: number;
    wall_clock: number;
  };
}

export async function translateTextBatch(
  apiBaseUrl: string,
  params: {
    texts: string[];
    source_language?: string | null;
    target_language: string;
  }
): Promise<TranslateBatchResponse> {
  const sessionId = await getSessionId();
  const res = await fetch(`${apiBaseUrl.replace(/\/$/, '')}/translate`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Session-ID': sessionId,
    },
    body: JSON.stringify({
      texts: params.texts,
      source_language: params.source_language || null,
      target_language: params.target_language,
    }),
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = typeof errBody.detail === 'string' ? errBody.detail : JSON.stringify(errBody.detail);
    } catch {
      // keep status string
    }
    throw new Error(detail);
  }

  return res.json();
}
