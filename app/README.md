# App Streamlit: vai haver match?

Interface em Streamlit para o trabalho de IA (speed dating). Preenches os dados de um encontro,
passo a passo, e a app estima a probabilidade de match com um de quatro modelos.

## Correr

```bash
pip install -r requirements.txt
streamlit run app.py
```

## O que tem

- **Assistente por passos:** Sobre ti, Parceiro, Encontro e, no modo Original, as notas que deste ao
  parceiro e as que ele te deu. Podes avançar, recuar e saltar entre passos.
- **Dois datasets** (barra lateral):
  - **Reduzido:** `speedDating_trab.csv`, as 12 colunas do trabalho.
  - **Original (completo):** `speedDating_completo.csv`, as colunas do trabalho mais as 12 notas
    do dataset original (OpenML 40536, Fisman e Iyengar, Columbia).
- **Quatro modelos:** Árvore de Decisão (CART), Regressão logística, Gradient boosting e Naive Bayes.
- **Avaliação:** accuracy, precision, recall e F1 em hold-out 70/30 e em 5-fold CV, com matrizes de
  confusão e curva de calibração.
- **Probabilidades calibradas e corte ajustável** (barra lateral).
- **Árvore:** desenho da árvore de decisão (só para o CART).

## Gerar `speedDating_completo.csv`

O ficheiro já vem incluído. Para o refazer, descarrega o ARFF do
[OpenML 40536](https://www.openml.org/search?type=data&id=40536) e corre:

```bash
python prepare_completo.py caminho/dataset_40536.arff
```

O script junta o ARFF ao CSV do trabalho pela posição das linhas (as 8378 linhas coincidem uma a uma;
o script verifica `age`, `age_o`, `like`, `prob` e `int_corr` antes de juntar).

## Notas

- `decision` e `decision_o` ficam **de fora** do modelo: juntas dão exatamente o `match`.
- `id` e `partner` só entram no modo Reduzido, se ligares a opção, porque identificam pessoas.
- Só ~16% dos encontros resultam em match, por isso a accuracy engana: olha para precision, recall e F1.
- **Calibração:** por defeito as probabilidades são calibradas (isotónica, com validação cruzada
  interna), para que "30%" queira dizer cerca de 30% de matches. Sem calibrar, o CART com classes
  balanceadas dá valores bem mais altos do que os outros modelos. A aba Avaliação mostra a curva de
  calibração para comparares.
- **Corte de decisão:** a app diz «match» a partir de um corte. Por defeito é automático (o que
  maximiza o F1 no 5-fold, por isso os números são um pouco otimistas) e também podes fixá-lo à mão.
- Os significados dos códigos (objetivo, frequências, duração) seguem o relatório do trabalho; os
  níveis intermédios das frequências seguem a convenção do dataset original.
