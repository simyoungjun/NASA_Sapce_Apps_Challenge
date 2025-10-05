// ai-ask.js
import {
  GoogleGenerativeAI,
  HarmCategory,
  HarmBlockThreshold,
} from "@google/generative-ai";
import dotenv from "dotenv";
dotenv.config();

const API_KEY = process.env.GEMINI_API_KEY;
if (!API_KEY) throw new Error("Missing GEMINI_API_KEY in .env");

const CHAT_MODEL = "gemini-2.5-flash"; // 안정 모델로 시작 권장

const SYSTEM_PROMPT = `
너는 우주/생명과학 논문 DB 도우미다.
- 영어로 최대한 간결하고 구조화해 답한다.
- HTML 태그, 마크다운, 특수문자 대신 순수 텍스트로만 답한다.
- 불확실하면 모른다고 말한다.

`;

const genAI = new GoogleGenerativeAI(API_KEY);

// 안전필터 완화(필요 시 조정). 전부 해제하고 싶으면 BLOCK_NONE.
const safetySettings = [
  { category: HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT, threshold: HarmBlockThreshold.BLOCK_NONE },
  { category: HarmCategory.HARM_CATEGORY_HARASSMENT,       threshold: HarmBlockThreshold.BLOCK_NONE },
  { category: HarmCategory.HARM_CATEGORY_HATE_SPEECH,       threshold: HarmBlockThreshold.BLOCK_NONE },
  { category: HarmCategory.HARM_CATEGORY_SEXUAL_CONTENT,    threshold: HarmBlockThreshold.BLOCK_NONE },
];

export async function askGemini(userQuery) {
  const model = genAI.getGenerativeModel({ model: CHAT_MODEL });

  const payload = {
    contents: [
      { role: "user", parts: [{ text: `${SYSTEM_PROMPT}\n\n[사용자 질문]\n${userQuery}` }] }
    ],
    generationConfig: { temperature: 0.3, maxOutputTokens: 800 },
    // safetySettings, // ← 안전필터 완화
  };

  const res = await model.generateContent(payload);

  // ---- 방어적 파싱 ----
  const r = res?.response;
  const text = r?.text?.() || "";
  const candidates = r?.candidates || [];

  // 안전 필터/후보 없음 체크
  if (!text.trim()) {
    const finish = candidates?.map(c => c.finishReason || "UNKNOWN").join(", ");
    const safety = candidates?.flatMap(c => c?.safetyRatings || []).map(s => `${s.category}:${s.probability}`).join(", ");
    console.warn("[AI-ASK] Empty text. finishReason=", finish, " safety=", safety);

    // 디버깅을 위해 원본 일부도 함께 반환
    return {
      model: CHAT_MODEL,
      answer: "",
      debug: {
        finishReason: finish || null,
        safetyRatings: safety || null,
      }
    };
  }

  return { model: CHAT_MODEL, answer: text };
}
