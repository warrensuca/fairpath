import type ChatAdapter from './adaptors';
import { ChatGPTAdapter } from './chatgpt';
import { ClaudeAdapter } from './claude';
import { DeepSeekAdapter } from './deepseek';
import { GeminiAdapter } from './gemini';

export function getAdapterForUrl(url: string): ChatAdapter | null {
  let hostname = '';
  try {
    hostname = new URL(url).hostname.toLowerCase();
  } catch {
    return null;
  }

  if (hostname.includes('gemini.google.com')) {
    return new GeminiAdapter();
  }
  if (hostname.includes('chat.deepseek.com') || hostname.includes('deepseek.com')) {
    return new DeepSeekAdapter();
  }
  if (hostname.includes('chatgpt.com') || hostname.includes('chat.openai.com')) {
    return new ChatGPTAdapter();
  }
  if (hostname.includes('claude.ai')) {
    return new ClaudeAdapter();
  }
  return null;
}
