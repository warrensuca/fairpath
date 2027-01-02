export type SiteName = 'gemini' | 'deepseek' | 'chatgpt' | 'claude';

export default interface ChatAdapter {
  readonly site: SiteName;
  readonly defaultModel: string;
  extractQuestion(): string | null;
  getComposer(): HTMLElement | null;
  insertText(text: string): void;
  getLatestResponseElement(): HTMLElement | null;
  extractLatestResponse(): string | null;
  replaceLatestResponse(translatedText: string): boolean;
  restoreLatestResponse(): boolean;
}

/**
 * Helper to extract text from contenteditable rich editors (Quill / ProseMirror)
 * that store lines inside <p> tags.
 */
export function extractParagraphText(composer: HTMLElement | null): string | null {
  if (!composer) return null;
  const paragraphs = Array.from(composer.querySelectorAll('p'));
  if (paragraphs.length > 0) {
    const joined = paragraphs
      .map((p) => (p.innerText || p.textContent || '').replace(/\u200B/g, ''))
      .join('\n')
      .trim();
    if (joined.length > 0) return joined;
  }
  const fallback = (composer.innerText || composer.textContent || '').replace(/\u200B/g, '').trim();
  return fallback.length > 0 ? fallback : null;
}

/**
 * Helper to replace text inside contenteditable <p>-based editors (Gemini, ChatGPT, Claude)
 * and trigger input events so the host SPA updates its internal state.
 */
export function insertParagraphText(composer: HTMLElement | null, text: string): void {
  if (!composer) return;
  composer.focus();

  const lines = text.split('\n');
  composer.innerHTML = '';
  for (const line of lines) {
    const p = document.createElement('p');
    if (line.length === 0) {
      p.appendChild(document.createElement('br'));
    } else {
      p.textContent = line;
    }
    composer.appendChild(p);
  }

  composer.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText', data: text }));
  composer.dispatchEvent(new Event('change', { bubbles: true }));
}

/**
 * Select the last (most recent) matching element across an ordered list of fallback selectors.
 */
export function queryLatestElement(selectors: string[]): HTMLElement | null {
  for (const selector of selectors) {
    const matches = document.querySelectorAll<HTMLElement>(selector);
    if (matches.length > 0) {
      return matches[matches.length - 1];
    }
  }
  return null;
}

const SKIP_TAG_NAMES = new Set([
  'CODE',
  'PRE',
  'SCRIPT',
  'STYLE',
  'NOSCRIPT',
  'SVG',
  'MATH',
  'TEXTAREA',
  'INPUT',
  'BUTTON',
]);

interface TextNodeSnapshot {
  nodes: Text[];
  originals: string[];
  leads: string[];
  trails: string[];
}

const nodeSnapshots = new WeakMap<HTMLElement, TextNodeSnapshot>();

function shouldSkipAncestor(node: Node, root: HTMLElement): boolean {
  let cur: Node | null = node.parentNode;
  while (cur && cur !== root) {
    if (cur instanceof HTMLElement) {
      if (SKIP_TAG_NAMES.has(cur.tagName)) return true;
      if (
        cur.classList.contains('katex') ||
        cur.classList.contains('katex-mathml') ||
        cur.classList.contains('MathJax') ||
        cur.hasAttribute('data-fairpath-skip')
      ) {
        return true;
      }
    }
    cur = cur.parentNode;
  }
  return false;
}

/**
 * Walk the DOM tree under `root` collecting only visible, translatable Node.TEXT_NODEs
 * (skipping code blocks, KaTeX/MathJax, SVGs, and whitespace-only nodes).
 * Preserves original nodeValues + leading/trailing whitespace for lossless in-place writes & restore.
 */
export function collectResponseTextNodes(root: HTMLElement | null): string[] {
  if (!root) return [];

  // If already translated once, reuse the original snapshot so re-translating uses clean originals
  const existing = nodeSnapshots.get(root);
  if (existing && root.dataset.fairpathTranslated === 'true') {
    return existing.originals.map((raw) => raw.trim());
  }

  const nodes: Text[] = [];
  const originals: string[] = [];
  const leads: string[] = [];
  const trails: string[] = [];
  const cores: string[] = [];

  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      if (node.nodeType !== Node.TEXT_NODE) return NodeFilter.FILTER_REJECT;
      const raw = node.nodeValue ?? '';
      if (!raw.trim()) return NodeFilter.FILTER_REJECT;
      if (shouldSkipAncestor(node, root)) return NodeFilter.FILTER_REJECT;
      return NodeFilter.FILTER_ACCEPT;
    },
  });

  let current: Node | null;
  while ((current = walker.nextNode())) {
    const textNode = current as Text;
    const raw = textNode.nodeValue ?? '';
    const match = raw.match(/^(\s*)([\s\S]*?)(\s*)$/);
    const lead = match ? match[1] : '';
    const core = match ? match[2] : raw.trim();
    const trail = match ? match[3] : '';

    if (!core) continue;
    nodes.push(textNode);
    originals.push(raw);
    leads.push(lead);
    trails.push(trail);
    cores.push(core);
  }

  nodeSnapshots.set(root, { nodes, originals, leads, trails });
  return cores;
}

/**
 * Write translated strings directly back to each captured Text node's `nodeValue` in-place,
 * keeping all surrounding markdown, bold, lists, links, code blocks, and KaTeX intact.
 */
export function applyTranslatedTextNodes(root: HTMLElement | null, translatedTexts: string[]): boolean {
  if (!root) return false;
  const snap = nodeSnapshots.get(root);
  if (!snap || snap.nodes.length === 0) return false;

  const count = Math.min(snap.nodes.length, translatedTexts.length);
  for (let i = 0; i < count; i++) {
    const node = snap.nodes[i];
    if (!node.isConnected) continue;
    node.nodeValue = `${snap.leads[i]}${translatedTexts[i]}${snap.trails[i]}`;
  }
  root.dataset.fairpathTranslated = 'true';
  return true;
}

/**
 * Backwards-compatible wrapper (replaces text nodes if snapshot exists).
 */
export function replaceResponseElement(el: HTMLElement | null, translatedText: string): boolean {
  if (!el) return false;
  const cores = collectResponseTextNodes(el);
  if (cores.length === 1) {
    return applyTranslatedTextNodes(el, [translatedText]);
  }
  return false;
}

/**
 * Restore every modified Text node's original `nodeValue` in-place.
 */
export function restoreResponseElement(el: HTMLElement | null): boolean {
  if (!el) return false;
  const snap = nodeSnapshots.get(el);
  if (!snap) return false;
  for (let i = 0; i < snap.nodes.length; i++) {
    const node = snap.nodes[i];
    if (node.isConnected) {
      node.nodeValue = snap.originals[i];
    }
  }
  delete el.dataset.fairpathTranslated;
  return true;
}
