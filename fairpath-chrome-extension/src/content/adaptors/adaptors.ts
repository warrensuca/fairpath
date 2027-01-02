export type SiteName = 'gemini' | 'deepseek' | 'chatgpt' | 'claude';

export default interface ChatAdapter {
  readonly site: SiteName;
  readonly defaultModel: string;
  extractQuestion(): string | null;
  getComposer(): HTMLElement | null;
  insertText(text: string): void;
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