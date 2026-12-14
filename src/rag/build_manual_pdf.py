"""Gerador do manual tecnico em PDF utilizado como base de conhecimento do pipeline RAG."""

from __future__ import annotations

from pathlib import Path
from fpdf import FPDF

from src.config import MANUAL_PDF_PATH

SECTIONS: list[tuple[str, list[str]]] = [
    (
        "1. Elegibilidade e Regras do Deposito a Prazo",
        [
            "O produto Deposito a Prazo Bancario e destinado a clientes pessoa fisica maiores de 18 anos com conta corrente ativa e cadastro regularizado.",
            "O aporte inicial minimo e de R$ 500,00, com prazo minimo de aplicacao de 30 dias corridos e prazo maximo de 1.080 dias.",
            "O resgate antecipado so e permitido apos o periodo de carencia de 30 dias. Em caso de resgate antes do vencimento, aplica-se a tabela regressiva de Imposto de Renda: 22,5% ate 180 dias, 20% de 181 a 360 dias, 17,5% de 361 a 720 dias e 15% acima de 720 dias.",
            "Clientes com credito em inadimplencia ativa (default = yes) precisam passar por analise manual de risco antes da contratacao.",
        ],
    ),
    (
        "2. Triagem de Chamados e Priorizacao de Campanhas",
        [
            "A triagem automatica estima a probabilidade de adesao antes do contato telefonico ou via celular usando o modelo classico treinado no historico de campanhas.",
            "Faixas de priorizacao comercial: probabilidade maior ou igual a 0,70 indica prioridade alta; entre 0,40 e 0,69 indica prioridade media; abaixo de 0,40 indica prioridade baixa.",
            "Regra obrigatoria contra vazamento de dados (data leakage): o campo duration (duracao da chamada em segundos) nao pode ser enviado na requisicao de prediacao pre-contato, pois so existe apos o encerramento da ligacao.",
            "Se o historico informar previous igual a 0, o campo poutcome deve ser obrigatoriamente nonexistent e pdays deve ser 999.",
        ],
    ),
    (
        "3. Procedimentos de Suporte Tecnico e Resolucao de Problemas",
        [
            "Erro de autenticacao 2FA ou token invalido: orientar o cliente a sincronizar o relogio automatico do dispositivo, limpar o cache do aplicativo e gerar novo codigo no menu Seguranca > Token Digital. Persistindo o erro, abrir chamado para o suporte N2.",
            "Falha ao contratar deposito a prazo no aplicativo ou internet banking: verificar se o saldo disponivel em conta cobre o aporte minimo de R$ 500,00 e confirmar se a versao do aplicativo esta atualizada. Caso apareca codigo ERR-DEP-403, verificar bloqueio preventivo de seguranca.",
            "Indisponibilidade de TED ou boleto para aporte: conferir janela bancaria das 06h30 as 17h00 em dias uteis para TED. Boletos compensam em ate 2 dias uteis.",
            "Desbloqueio de conta por excesso de tentativas de senha: o desbloqueio exige validacao biometrica no aplicativo ou confirmacao documental em agencia.",
            "SLA oficial de atendimento tecnico: 4 horas uteis para incidentes criticos (indisponibilidade de acesso ou falha de transacao), 24 horas uteis para chamados altos e 48 horas uteis para solicitacoes padrao.",
        ],
    ),
    (
        "4. Privacidade, Seguranca e Conformidade LGPD",
        [
            "Todo texto enviado ao assistente de suporte passa por sanitizacao automatica de dados pessoais (Privacy by Design) antes de qualquer consulta a modelos de linguagem externos.",
            "Dados pessoais mascarados automaticamente: CPF, CNPJ, endereco de e-mail, numero de telefone, numero de cartao de credito e senhas informadas por engano no texto.",
            "E estritamente proibido solicitar ou armazenar senhas de acesso, codigos CVV ou tokens temporarios nos chamados de suporte.",
            "Os registros operacionais de auditoria nao armazenam dados pessoais em texto aberto e seguem politica de retencao maxima de 90 dias, em conformidade com a Lei Geral de Protecao de Dados (Lei 13.709/2018).",
        ],
    ),
    (
        "5. Escalonamento e Canais Oficiais de Atendimento",
        [
            "Quando o problema nao estiver previsto neste manual ou envolver contestacao financeira, o analista deve escalonar o chamado para a fila de Suporte Especializado N2 informando o numero do protocolo.",
            "O horario oficial de atendimento da central tecnica e de segunda a sexta-feira, das 08h00 as 20h00, exceto feriados nacionais.",
            "Casos nao resolvidos apos o prazo de SLA podem ser encaminhados a Ouvidoria pelo protocolo de segundo nivel.",
        ],
    ),
]


def build_manual_pdf(output_path: Path = MANUAL_PDF_PATH) -> Path:
    """Gera o arquivo PDF do manual de suporte bancario com paginacao estruturada."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    for idx, (title, paragraphs) in enumerate(SECTIONS):
        pdf.add_page()
        if idx == 0:
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(
                pdf.epw,
                9,
                "Manual Tecnico de Suporte e Operacoes Bancarias",
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.set_font("Helvetica", "", 10)
            pdf.multi_cell(
                pdf.epw,
                6,
                "Base oficial de conhecimento para atendimento de deposito a prazo, triagem, SLA e LGPD.",
                new_x="LMARGIN",
                new_y="NEXT",
            )
            pdf.ln(4)

        pdf.set_font("Helvetica", "B", 13)
        pdf.multi_cell(pdf.epw, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
        pdf.set_font("Helvetica", "", 11)
        for paragraph in paragraphs:
            pdf.multi_cell(pdf.epw, 6.5, paragraph, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2)

    pdf.output(str(output_path))
    return output_path


if __name__ == "__main__":
    generated = build_manual_pdf()
    print(f"Manual PDF gerado em: {generated}")
