// rag-embed.js
import { GoogleGenerativeAI } from "@google/generative-ai";
import dotenv from "dotenv";
dotenv.config();

const API_KEY = process.env.GEMINI_API_KEY;                 // <-- 반드시 설정
const MODEL = "text-embedding-004";
const OUTPUT_DIM = Number(768);

const genAI = new GoogleGenerativeAI(API_KEY);

export async function embedQuery(text) {
  const model = genAI.getGenerativeModel({ model: MODEL });

  // ⬇️ 임베딩 API의 올바른 페이로드 형태
  const res = await model.embedContent({
    content: { parts: [{ text }] },       // 문자열이 아니라 Content 객체
    taskType: "RETRIEVAL_QUERY",          // 선택 (쿼리/문서 구분)
    outputDimensionality: OUTPUT_DIM      // 선택 (차원 수)
  });

  // values 추출
  const values = res?.embedding?.values || res?.embedding;
  if (!values) throw new Error("No embedding returned");
  return Float32Array.from(values);
}
