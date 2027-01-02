import { type default as ChatAdapter, extractParagraphText, insertParagraphText } from './adaptors';

/**
 * Claude (claude.ai)
 * - Conversation & root: div with aria-label="Write your prompt to Claude" and role="textbox" containing <p>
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
}
