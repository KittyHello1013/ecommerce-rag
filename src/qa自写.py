from langchain_deepseek import ChatDeepSeek
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import HumanMessage,AIMessage

model = ChatDeepSeek(
  model="deepseek-flash"
)
# ---------- 1. 加载嵌入模型与本地索引 
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
vector_store = FAISS.load_local(
  "./data/faiss_db",
  embeddings,
  allow_dangerous_deserialization=True
)

# 提示词，用placeholder占位注入历史消息
system_prompt = """
            你是一名电商客服，只能依据下面提供的参考资料回答问题。
            必须遵守以下规则：
            1. 只能依据参考资料回答，不要使用参考资料以外的知识；
            2. 如果参考资料不足以回答问题，明确回答“根据现有资料无法回答”，不要编造；
            3. 回答末尾用 [块号] 的形式标注引用的块号，例如 [130]
            4. 回答简洁，分点不超过 5 条，不带"**"等格式符号
            5. 无法回答或需要追问澄清时，不要标注块号。
            参考资料：
            {context}
            """ 
prompt = ChatPromptTemplate.from_messages(
  [
    ("system",system_prompt),   
    # 动态注入回话
    MessagesPlaceholder("history"),
    ("user","用户提问{input}"),
  ]
)
history = []

THRESHOLD = 0.45          # 暂定拒答阈值，后续按验证集调整

# ---------- 工具函数 ----------
def build_context(hits):
    """把 Top4 拼成 [块号 | 来源文件] + 正文，块间空行分隔"""
    parts = []
    for doc, _score in hits:
        chunk_id = doc.metadata.get("chunk_id", "?")
        source = doc.metadata.get("source", "未知")
        parts.append(f"[块号 {chunk_id} | {source}]\n{doc.page_content}")
    return "\n\n".join(parts)

chain = ( prompt | model | StrOutputParser())

GREETINGS = {
    "你好", "您好", "hi", "hello", "hey", "嗨", "哈喽", "在吗", "在不在",
    "早上好", "上午好", "下午好", "晚上好",
    "谢谢", "感谢", "再见", "拜拜", "bye",
}

REPLY = {
    "thanks": "不客气，还有其他问题随时问我。",
    "bye": "再见，祝使用愉快！",
}

def is_greeting(text: str) -> bool:
    """整句去掉空格和标点、转小写后，是否完全等于问候词"""
    cleaned = text.strip().lower()
    for ch in " \t，。！？!?,.~～、":
        cleaned = cleaned.replace(ch, "")
    return cleaned in GREETINGS

def greeting_reply(text: str) -> str:
    cleaned = text.strip().lower()
    for ch in " \t，。！？!?,.~～、":
        cleaned = cleaned.replace(ch, "")
    if cleaned in ("谢谢", "感谢"):
        return REPLY["thanks"]
    if cleaned in ("再见", "拜拜", "bye"):
        return REPLY["bye"]
    return "你好！我是电商客服助手，可以帮你解答扫地/扫拖机器人的选购、使用和保养问题。"

FALLBACK_PROMPT = """你是电商客服的意图判断助手。用户的问题没有匹配到知识库资料。
你只能做以下几件事：
1. 判断意图：问候闲聊 / 问题不完整 / 超出服务范围
2. 问候闲聊：友好回应，并引导用户询问扫地机器人的选购、使用、保养问题
3. 问题不完整：请用户补充具体问题，并给一个示例
4. 超出范围：礼貌说明只能解答扫地/扫拖机器人相关问题
禁止回答任何产品参数、价格、订单问题，禁止编造信息。

回复不超过两句话。"""

fallback_prompt = ChatPromptTemplate.from_messages([
    ("system", FALLBACK_PROMPT),
    ("user", "{input}"),
])

fallback_chain = fallback_prompt | model | StrOutputParser()

while 1 :
    input_user = input("请输入问题：").strip()
  
    if is_greeting(input_user):
        print("ai回复：", greeting_reply(input_user))
        continue
    # 1) 带分数检索 Top4
    hits = vector_store.similarity_search_with_score(input_user, k=4)
    # 2) 拒答判断：Top1 余弦 < 0.45 → 调用大模型理解用户意图引导询问
    top_cos = (1 - float(hits[0][1]) / 2) if hits else 0.0
    
    if top_cos < THRESHOLD:
        print(f"(最高相似度 {top_cos:.3f} < {THRESHOLD})\n")
        reply = fallback_chain.invoke({"input": input_user})
        print("ai回复：", reply)
        continue
    # 3) 拼带出处的 context，再进链生成
    context = build_context(hits)
    res = chain.invoke({
        "input": input_user,
        # 这两个是额外给大模型的，才能rag检索和记忆
        "context": context,
        "history": history,
    })
    print(f"ai回复：（最高相似度 {top_cos:.3f})\n",res)
    # 进行消息注入
    history.append(HumanMessage(content=input_user))
    history.append(AIMessage(content=res))
    # 只看最后三轮，减少token用量
    history[:]=history[-6:]


