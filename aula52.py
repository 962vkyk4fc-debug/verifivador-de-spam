import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TextVectorization, Embedding, GlobalAveragePooling1D, Dense
import numpy as np

# Configuração da página do Streamlit
st.set_page_config(page_title="Detector de Spam com IA", page_icon="🛡️", layout="centered")

# --- Função de Treinamento do Modelo (Template) ---
def treinar_modelo_template():
    mensagens_treino = [
        # Exemplos de Spam
        "Ganhe dinheiro rápido trabalhando de casa! Clique aqui agora!",
        "VOCÊ GANHOU UM IPHONE GRÁTIS!!! CONFIRME SEUS DADOS AGORA.",
        "Urgente: sua conta bancária foi bloqueada. Acesse o link para desbloquear.",
        "Compre Bitcoin com 500% de lucro garantido em 2 dias.",
        "Desconto exclusivo apenas hoje! Compre remédio sem receita.",
        # Exemplos de Não Spam (Ham)
        "Oi, você vai para a reunião de desenvolvimento amanhã às 14h?",
        "Segue em anexo o relatório técnico do modelo de machine learning.",
        "Tudo bem? Vamos almoçar mais tarde?",
        "Seu código foi revisado e o pull request foi aprovado com sucesso.",
        "Não se esqueça de levar o notebook para o escritório amanhã."
    ]
    
    # 1 para Spam, 0 para Não Spam
    labels = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.float32)

    # Camada de Vetorização de Texto
    max_features = 1000
    sequence_length = 50
    vectorize_layer = TextVectorization(
        max_tokens=max_features,
        output_mode='int',
        output_sequence_length=sequence_length
    )
    vectorize_layer.adapt(mensagens_treino)

    # Construção do Modelo com Input explícito para evitar erros de mapeamento
    model = Sequential([
        tf.keras.Input(shape=(1,), dtype=tf.string),
        vectorize_layer,
        Embedding(max_features, 16),
        GlobalAveragePooling1D(),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # Treinamento usando arrays preparados
    X_treino = np.array(mensagens_treino, dtype=object)
    model.fit(X_treino, labels, epochs=30, verbose=0)
    
    return model

# Inicializa o modelo a cada execução da página (leve para o template)
modelo = treinar_modelo_template()

# --- Interface do Usuário (Streamlit) ---
st.title("🛡️ Classificador de Spam com TensorFlow")
st.write("Insira o conteúdo do e-mail abaixo para verificar se a mensagem é segura ou se trata de um Spam.")

# Seção de Exemplos de Referência
with st.expander("💡 Ver exemplos de referência da base"):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Exemplos de Spam:**")
        st.caption("- GANHOU UM IPHONE GRÁTIS! CONFIRME SEUS DADOS.")
        st.caption("- Urgente: sua conta bancária foi bloqueada. Acesse o link.")
    with col2:
        st.markdown("**Exemplos de Não Spam:**")
        st.caption("- Segue em anexo o relatório técnico do modelo.")
        st.caption("- Oi, você vai para a reunião de amanhã?")

st.markdown("---")

# Input do usuário
email_input = st.text_area("Cole a mensagem do e-mail aqui:", height=150, placeholder="Ex: Olá, segue o link para acessar a apresentação...")

if st.button("Analisar Mensagem", use_container_width=True):
    if email_input.strip() == "":
        st.warning("Por favor, digite ou cole alguma mensagem para analisar.")
    else:
        # Predição com o input convertido de forma segura para o TensorFlow
        input_data = np.array([email_input], dtype=object)
        predicao = modelo.predict(input_data)[0][0]
        
        st.subheader("Resultado da Análise:")
        
        # Limiar de decisão (Threshold de 50%)
        if predicao >= 0.5:
            st.error(f"🚨 **Alerta de Spam!** (Confiança de IA: {predicao:.2%})")
            st.markdown("> **Recomendação:** Não clique em links e não forneça informações pessoais contidas nesta mensagem.")
        else:
            st.success(f"✅ **Mensagem Segura!** (Chance de ser spam: {predicao:.2%})")
            st.markdown("> **Recomendação:** Esta mensagem parece legítima para o modelo.")
            