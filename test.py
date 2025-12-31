from dotenv import load_dotenv
load_dotenv()

import os
from google import genai
from google.genai import types

# 檢查 API key 是否存在
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("❌ 找不到 GOOGLE_API_KEY")
    print("請確認 .env 檔案中有設定:")
    print("GOOGLE_API_KEY=...")
else:
    print(f"✅ API Key 已載入: {api_key[:8]}...{api_key[-4:]}")
    print()

    try:
        # 初始化客戶端
        client = genai.Client(api_key=api_key)

        # 測試 API 連線 - 使用最新的模型
        response = client.models.generate_content(
            model='gemini-2.0-flash-exp',
            contents='Say hi in one word'
        )

        print("✅ API Key 有效!")
        print(f"測試回應: {response.text}")
        print()

        # 列出所有可用的模型
        print("📋 正在查詢所有可用的 Gemini 模型...")
        print()

        models = client.models.list()

        print(f"✅ 你的 API key 可用的模型:")
        print()

        for model in models:
            print(f"  • {model.name}")
            if hasattr(model, 'display_name'):
                print(f"    顯示名稱: {model.display_name}")
            print()

    except Exception as e:
        print(f"❌ 錯誤: {e}")
        print()
        print("可能的原因:")
        print("  1. API Key 無效")
        print("  2. 網路連線問題")
        print("  3. 尚未啟用 Gemini API")
        print()
        print("請前往: https://aistudio.google.com/apikey")
