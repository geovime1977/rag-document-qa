"""
RAG Pipeline — Consulta Inteligente sobre Documentos
Caso D: Responder perguntas sobre documentos internos usando LLM + embeddings.
Stack: sentence-transformers (local) + ChromaDB + Anthropic Claude API
"""

import os
import json
import numpy as np
import chromadb
from chromadb.config import Settings
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer

# ══════════════════════════════════════════════════════════
# 1. CORPUS DE DOCUMENTOS (simula base de conhecimento interna)
# ══════════════════════════════════════════════════════════

DOCUMENTS = [
    {
        "id": "politica_cancelamento",
        "title": "Política de Cancelamento",
        "text": """
Os clientes podem cancelar sua assinatura a qualquer momento pelo painel de controle,
na seção Configurações > Assinatura > Cancelar Plano. O cancelamento entra em vigor
ao final do período pago atual — não há interrupção imediata do acesso.

Para planos mensais, o cancelamento deve ser solicitado até 3 dias antes da data de
renovação para não ser cobrado no próximo ciclo. Para planos anuais, o pedido de
cancelamento gera reembolso proporcional aos meses restantes, descontada uma taxa
administrativa de 10%.

Após o cancelamento, os dados do cliente ficam disponíveis por 90 dias para exportação.
Após esse prazo, são deletados permanentemente em conformidade com a LGPD.
Os dados podem ser exportados em formato CSV, JSON ou PDF pelo painel de controle.

Para cancelamento de contas corporativas com mais de 10 usuários, entre em contato
com o Customer Success para agendar a migração e transferência de dados.
        """,
    },
    {
        "id": "sla_suporte",
        "title": "SLA — Níveis de Suporte",
        "text": """
Nosso SLA (Service Level Agreement) varia conforme o plano contratado:

Plano Básico:
- Canais: email e chat (horário comercial, seg-sex 9h–18h)
- Primeiro contato: até 24 horas úteis
- Resolução: até 5 dias úteis

Plano Professional:
- Canais: email, chat e telefone (seg-sex 8h–20h)
- Primeiro contato: até 8 horas úteis
- Resolução: até 3 dias úteis

Plano Enterprise:
- Canais: email, chat, telefone e Slack dedicado (24/7)
- Primeiro contato: até 2 horas
- Resolução: até 1 dia útil
- Customer Success Manager dedicado

Incidentes críticos (plataforma indisponível) recebem tratamento prioritário
independente do plano, com status page atualizado a cada 30 minutos em status.empresa.com.br.
        """,
    },
    {
        "id": "integracao_api",
        "title": "Guia de Integração da API",
        "text": """
Nossa API REST está disponível em https://api.empresa.com.br/v2.
A documentação completa está em https://docs.empresa.com.br/api.

Autenticação: Bearer Token — gere sua chave em Configurações > API > Nova Chave.
Todas as requisições devem incluir o header: Authorization: Bearer {sua_chave}

Limites de requisição por plano:
- Básico: 1.000 req/hora
- Professional: 10.000 req/hora
- Enterprise: sem limite (fair use policy)

Principais endpoints:
- GET /users — lista usuários da conta
- POST /tickets — cria novo ticket
- GET /reports/{id} — busca relatório por ID
- POST /webhooks — registra URL para notificações

Webhooks: configure URLs para receber notificações em tempo real de eventos como
ticket_criado, pagamento_processado, usuario_adicionado. Cada requisição de webhook
inclui o header X-Signature com HMAC-SHA256 para validação de autenticidade.

Rate limit headers: X-RateLimit-Remaining e X-RateLimit-Reset são retornados em
toda resposta para monitoramento do consumo.
        """,
    },
    {
        "id": "planos_precos",
        "title": "Planos e Preços",
        "text": """
Plano Básico — R$ 99/mês ou R$ 990/ano (2 meses grátis):
- Até 5 usuários
- 10 GB de armazenamento
- Relatórios básicos
- Suporte por email

Plano Professional — R$ 299/mês ou R$ 2.990/ano:
- Até 25 usuários
- 100 GB de armazenamento
- Relatórios avançados e customizáveis
- Integração com Slack, Google Drive, Zapier
- Suporte por email, chat e telefone
- API com 10.000 req/hora

Plano Enterprise — a partir de R$ 899/mês (cotação personalizada para >100 usuários):
- Usuários ilimitados
- Armazenamento ilimitado
- SSO / SAML / Active Directory
- SLA dedicado 24/7
- Customer Success Manager
- Contrato anual com desconto negociável

Período de trial gratuito: 14 dias sem cartão de crédito, com funcionalidades do
plano Professional. Ao término do trial, é necessário escolher um plano ou a conta
é suspensa (dados mantidos por 30 dias).
        """,
    },
    {
        "id": "seguranca_lgpd",
        "title": "Segurança e Conformidade LGPD",
        "text": """
Nossa plataforma é certificada ISO 27001 e SOC 2 Type II.
Todos os dados são criptografados em trânsito (TLS 1.3) e em repouso (AES-256).

Conformidade com a LGPD (Lei Geral de Proteção de Dados):
- Os dados pessoais dos usuários são coletados apenas para finalidades específicas
  declaradas em nosso contrato de processamento de dados (DPA).
- Disponibilizamos o DPA para assinatura em docs.empresa.com.br/dpa.
- Relatório de impacto (RIPD) disponível mediante solicitação ao DPO.
- Contato do DPO: dpo@empresa.com.br

Direitos do titular de dados:
- Acesso: solicite seus dados em Configurações > Privacidade > Exportar Dados
- Correção: atualize diretamente no painel ou contate o suporte
- Eliminação: após cancelamento, eliminação em 90 dias (ver política de cancelamento)
- Portabilidade: exportação em formatos abertos (CSV, JSON)

Backups: realizados diariamente com retenção de 30 dias.
Recuperação de desastres: RTO < 4 horas, RPO < 1 hora.
Servidores hospedados no Brasil (AWS São Paulo — sa-east-1).
        """,
    },
]

# ══════════════════════════════════════════════════════════
# 2. CHUNKING — divide documentos longos em trechos
# ══════════════════════════════════════════════════════════

def chunk_document(doc: dict, chunk_size: int = 300, overlap: int = 50) -> list[dict]:
    """Divide o texto em chunks com overlap para não perder contexto nas bordas."""
    words = doc["text"].split()
    chunks = []
    i = 0
    chunk_id = 0
    while i < len(words):
        chunk_words = words[i: i + chunk_size]
        chunks.append({
            "id":    f"{doc['id']}_chunk{chunk_id}",
            "text":  " ".join(chunk_words),
            "title": doc["title"],
            "doc_id": doc["id"],
        })
        i += chunk_size - overlap
        chunk_id += 1
    return chunks

all_chunks = []
for doc in DOCUMENTS:
    all_chunks.extend(chunk_document(doc))

print(f"Documentos: {len(DOCUMENTS)}  |  Chunks gerados: {len(all_chunks)}")

# ══════════════════════════════════════════════════════════
# 3. EMBEDDINGS — converte texto em vetores semânticos
# ══════════════════════════════════════════════════════════

print("Carregando modelo de embeddings...")
embed_model = SentenceTransformer("all-MiniLM-L6-v2")  # 80MB, rápido, multilíngue básico

texts = [c["text"] for c in all_chunks]
embeddings = embed_model.encode(texts, show_progress_bar=False)
print(f"Embeddings gerados: {embeddings.shape}  ({embeddings.shape[1]}D por chunk)")

# ══════════════════════════════════════════════════════════
# 4. VECTOR STORE — índice para busca por similaridade
# ══════════════════════════════════════════════════════════

chroma_client = chromadb.Client(Settings(anonymized_telemetry=False))
collection = chroma_client.get_or_create_collection(
    name="empresa_docs",
    metadata={"hnsw:space": "cosine"},   # similaridade coseno
)

collection.add(
    ids=[c["id"] for c in all_chunks],
    embeddings=embeddings.tolist(),
    documents=[c["text"] for c in all_chunks],
    metadatas=[{"title": c["title"], "doc_id": c["doc_id"]} for c in all_chunks],
)
print(f"ChromaDB: {collection.count()} chunks indexados")

# ══════════════════════════════════════════════════════════
# 5. RETRIEVAL — busca os chunks mais relevantes
# ══════════════════════════════════════════════════════════

def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """Busca os top_k chunks mais semanticamente similares à query."""
    query_embedding = embed_model.encode([query])[0].tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "text":     results["documents"][0][i],
            "title":    results["metadatas"][0][i]["title"],
            "distance": results["distances"][0][i],
        }
        for i in range(len(results["documents"][0]))
    ]

# ══════════════════════════════════════════════════════════
# 6. GERAÇÃO — LLM responde com base nos chunks recuperados
# ══════════════════════════════════════════════════════════

client = Anthropic()

SYSTEM_PROMPT = """Você é um assistente de suporte ao cliente especializado.
Responda apenas com base nos trechos de documentação fornecidos no contexto.
Se a resposta não estiver no contexto, diga explicitamente que não encontrou
a informação e oriente o cliente a entrar em contato com o suporte.
Seja direto e objetivo. Responda em português."""

def rag_answer(question: str, top_k: int = 3, verbose: bool = True) -> str:
    # Retrieval
    chunks = retrieve(question, top_k=top_k)

    if verbose:
        print(f"\n  Chunks recuperados para: '{question}'")
        for i, c in enumerate(chunks):
            print(f"    [{i+1}] {c['title']} (dist={c['distance']:.3f})")

    # Monta o contexto
    context = "\n\n---\n\n".join(
        f"[{c['title']}]\n{c['text']}" for c in chunks
    )

    # Geração via Claude
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",   # rápido e barato para RAG
        max_tokens=512,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": f"Contexto:\n{context}\n\nPergunta: {question}",
        }],
    )
    return response.content[0].text

# ══════════════════════════════════════════════════════════
# 7. DEMO — PERGUNTAS REAIS DE CLIENTES
# ══════════════════════════════════════════════════════════

questions = [
    "Como faço para cancelar minha assinatura?",
    "Qual é o prazo de atendimento do plano Professional?",
    "Qual é o limite de requisições da API no plano básico?",
    "O que acontece com meus dados após o cancelamento?",
    "Vocês são certificados para conformidade com a LGPD?",
]

print(f"\n{'='*60}")
print(f"  DEMO RAG — PERGUNTAS E RESPOSTAS")
print(f"{'='*60}")

for q in questions:
    print(f"\nQ: {q}")
    answer = rag_answer(q, verbose=True)
    print(f"\nR: {answer}")
    print(f"\n{'-'*60}")
