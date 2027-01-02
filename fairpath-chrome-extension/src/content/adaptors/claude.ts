import {
  type default as ChatAdapter,
  extractParagraphText,
  insertParagraphText,
  queryLatestElement,
  replaceResponseElement,
  restoreResponseElement,
} from './adaptors';

/**
 * Claude (claude.ai)
 * - Composer: div with aria-label="Write your prompt to Claude" and role="textbox" containing <p>
 * - Response: container with data-cds="AssistantMessage"
 */
export class ClaudeAdapter implements ChatAdapter {
  readonly site = 'claude' as const;
  readonly defaultModel = 'anthropic/claude-3-5-haiku';

  getComposer(): HTMLElement | null {
    return (
      document.querySelector<HTMLElement>(
        'div[role="textbox"][aria-label*="Write your prompt to Claude"]'
      ) ||
      document.querySelector<HTMLElement>('div.ProseMirror[role="textbox"]') ||
      document.querySelector<HTMLElement>('div[role="textbox"][contenteditable="true"]')
    );
  }

  extractQuestion(): string | null {
    return extractParagraphText(this.getComposer());
  }

  insertText(text: string): void {
    insertParagraphText(this.getComposer(), text);
  }

  getLatestResponseElement(): HTMLElement | null {
    return queryLatestElement([
      '[data-cds="AssistantMessage"]',
      '[data-testid*="assistant-message"]',
    ]);
  }

  extractLatestResponse(): string | null {
    const el = this.getLatestResponseElement();
    const text = el ? (el.innerText || el.textContent || '').trim() : '';
    return text.length > 0 ? text : null;
  }

  replaceLatestResponse(translatedText: string): boolean {
    return replaceResponseElement(this.getLatestResponseElement(), translatedText);
  }

  restoreLatestResponse(): boolean {
    return restoreResponseElement(this.getLatestResponseElement());
  }
}
