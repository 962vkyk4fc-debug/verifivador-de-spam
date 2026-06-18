import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import TextVectorization

# 1. Configuração da página do Streamlit
st.set_page_config(
    page_title="Engenharia de ML - Filtro de Spam", 
    page_icon="🛡️", 
    layout="wide"
)

st.title("🛡️ Detector de Spam com TensorFlow & Streamlit")
st.markdown("---")

# 2. Base de Conhecimento Requisitada (Exemplos de Referência)
LISTA_SPAM = [
    "ganhe dinheiro facil trabalhando em casa clique aqui",
    "voce ganhou um premio de 1 milhao de reais confirme seus dados",
    "compre bitcoin agora com 50% de desconto oportunidade unica",
    "sua conta bancaria foi bloqueada clique no link para reativar",
    "promocao imperdivel aumente seus rendimentos hoje mesmo",
    "clique aqui para resgatar seu cupom de desconto exclusivo",
    "ganhe seguidores no instagram gratis sem senha"
]

LISTA_HAM = [
    "segue em anexo o relatorio da reuniao de ontem",
    "oi tudo bem? vamos almocar juntos hoje?",
    "confirmacao de recebimento do seu curriculo",
    "lembrete da consulta medica amanha as 14h",
    "sua fatura do cartao ja esta disponivel para pagamento",
    "preciso da sua ajuda para revisar o codigo do projeto",
    "reuniao de alinhamento cancelada devido ao feriado"
]

# 3. Pipeline de Machine Learning (TensorFlow)
@st.cache_resource
def treinar_e_inicializar_modelo():
    """
    Inicializa a camada de vetorização e treina uma rede neural rápida (MLP)
    baseada nos dados locais de referência.
    """
    todos_textos = LISTA_SPAM + LISTA_HAM
    # 1 para Spam, 0 para Ham (Não Spam)
    labels = np.array([1] * len(LISTA_SPAM) + [0] * len(LISTA_HAM), dtype=np.float32)
    
    # Camada de Vetorização moderna do Keras
    max_features = 1000
    sequence_length = 30
    vectorize_layer = TextVectorization(
        max_tokens=max_features,
        output_mode='int',
        output_sequence_length=sequence_length
    )
    vectorize_layer.adapt(todos_textos)
    
    # Arquitetura do Modelo
    model = tf.keras.Sequential([
        vectorize_layer,
        tf.keras.layers.Embedding(max_features, 16, input_length=sequence_length),
        tf.keras.layers.GlobalAveragePooling1D(),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dropout(0.2), # Regularização para evitar overfitting
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Treinamento rápido (Overfitting controlado para o cenário de template)
    model.fit(np.array(todos_textos), labels, epochs=80, verbose=0)
    
    return model

# Instancia o modelo uma única vez
with st.spinner("Inicializando motor de Inteligência Artificial..."):
    model_ia = treinar_e_inicializar_modelo()

# 4. Interface Gráfica (Layout em Colunas)
col_input, col_info = st.columns([2, 1])

with col_input:
    st.subheader("📥 Análise de Mensagem")
    email_input = st.text_area(
        "Copie e cole o conteúdo do e-mail recebido aqui:",
        height=200,
        placeholder="Ex: Olá Fulano, tudo bem? Segue o relatório que você me pediu..."
    )
    
    if st.button("Verificar com TensorFlow", use_container_width=True):
        if not email_input.strip():
            st.warning("⚠️ O campo de texto está vazio. Por favor, insira uma mensagem.")
        else:
            texto_normalizado = email_input.lower().strip()
            
            # Predição utilizando o modelo treinado
            # O TensorFlow espera um array/tensor como entrada
            predicao = model_ia.predict(np.array([texto_normalizado]), verbose=0)[0][0]
            
            st.markdown("### Resultado da Classificação:")
            
            # Threshold clássico de 0.5 para classificação binária
            if predicao >= 0.5:
                st.error(f"🚨 **Esta mensagem é um SPAM!**")
                st.metric(label="Confiança do Modelo (Spam)", value=f"{predicao * 100:.2f}%")
                st.write("O TensorFlow identificou padrões semânticos típicos de e-mails maliciosos ou indesejados.")
            else:
                st.success(f"✅ **Esta mensagem NÃO é spam! (E-mail Seguro)**")
                st.metric(label="Confiança do Modelo (Seguro)", value=f"{(1 - predicao) * 100:.2f}%")
                st.write("A inteligência artificial classificou esta mensagem como legítima e segura para sua caixa de entrada.")

with col_info:
    st.subheader("📋 Exemplos de Referência")
    st.write("A inteligência artificial analisa a estrutura com base nos seguintes dados pré-definidos:")
    
    with st.expander("🔴 Mensagens de Spam (Exemplos)", expanded=True):
        for item in LISTA_SPAM:
            st.markdown(f"- *\"{item}\"*")
            
    with st.expander("🟢 Mensagens Legítimas (Exemplos)", expanded=True):
        for item in LISTA_HAM:
            st.markdown(f"- *\"{item}\"*")