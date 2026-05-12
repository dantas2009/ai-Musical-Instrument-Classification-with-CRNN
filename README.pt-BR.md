# Classificacao de Instrumentos Musicais com CRNN

> [Read in English](README.md)

Este projeto explora a classificacao de instrumentos musicais a partir de sinais de audio usando uma Rede Neural Convolucional Recorrente (CRNN). O objetivo e identificar qual instrumento esta presente em uma amostra de audio entre quatro classes: bateria, guitarra, piano e violino.

O projeto foi desenvolvido como parte da disciplina de Redes Neurais Artificiais no Senac Sao Paulo e tem como foco entender como o padrao sonoro, o timbre, o conteudo harmonico e a evolucao temporal de cada instrumento podem ser transformados em caracteristicas aprendidas por uma rede neural.

## Motivacao

Em um contexto de producao musical, separar audios por instrumento manualmente pode ser um processo lento e dependente de avaliadores especialistas. Este projeto propoe um pipeline baseado em IA para reduzir esse esforco, classificando automaticamente amostras de audio conforme a familia do instrumento.

## Ideia Principal

Em vez de enviar o audio bruto diretamente para o modelo, o sinal sonoro e transformado em uma representacao visual e temporal. Cada segmento de audio e convertido em mapas de caracteristicas parecidos com canais de uma imagem:

- Espectrograma de Mel: captura informacoes de frequencia alinhadas a percepcao humana.
- MFCC: representa timbre e textura espectral.
- Chroma STFT: captura informacoes harmonicas e de altura musical.

Essas caracteristicas sao normalizadas e combinadas em um tensor usado pelo modelo CRNN.

## Dataset

O projeto utiliza o Musical Instruments Sound Dataset, disponivel no Kaggle:

https://www.kaggle.com/datasets/soumendraprasad/musical-instruments-sound-dataset

Classes utilizadas:

- Sound_Drum
- Sound_Guitar
- Sound_Piano
- Sound_Violin

Durante a auditoria dos dados, foram encontradas inconsistencias no metadata original, incluindo sons de bateria rotulados incorretamente como violino. O notebook inclui uma etapa de higienizacao para corrigir esses rotulos antes do treinamento.

## Metodologia

O pipeline segue estes passos principais:

1. Carregamento e auditoria dos metadados.
2. Correcao de rotulos inconsistentes.
3. Normalizacao de volume do audio.
4. Remocao de silencio nas extremidades.
5. Segmentacao dos audios em janelas de 3 segundos.
6. Aplicacao de data augmentation nas amostras de treino.
7. Extracao de MFCC e Chroma.
8. Normalizacao independente das caracteristicas.
9. Conversao das caracteristicas em tensores de tamanho fixo.
10. Treinamento e avaliacao de um modelo CRNN.

A janela de 3 segundos foi escolhida por oferecer contexto temporal suficiente para capturar ataque, sustentacao, decaimento e release dos instrumentos, mantendo o tamanho de entrada viavel para treinamento.

## Arquitetura do Modelo

O modelo final usa uma arquitetura CRNN:

- Blocos CNN extraem padroes espaciais da representacao do audio.
- Camadas GRU aprendem a evolucao temporal do som.
- Ativacoes ELU ajudam o modelo a lidar com caracteristicas de audio normalizadas.
- Dropout e regularizacao L2 reduzem overfitting.
- A saida Softmax prediz uma das quatro classes de instrumento.

Uma CNN simples tambem foi testada como baseline. A abordagem CRNN apresentou melhor desempenho por considerar nao apenas a aparencia do audio no dominio da frequencia, mas tambem como o som muda ao longo do tempo.

## Resultados

A documentacao do projeto relata acuracia final aproximada de 87% com a CRNN. A saida atualmente salva no notebook mostra 83% de acuracia no conjunto de teste, com desempenho especialmente forte na classificacao de violino.

Relatorio atual do notebook:

- Sound_Drum: F1-score 0.78
- Sound_Guitar: F1-score 0.78
- Sound_Piano: F1-score 0.81
- Sound_Violin: F1-score 0.95
- Acuracia geral: 0.83

Essa diferenca pode ocorrer por selecao aleatoria de segmentos, aleatoriedade no aumento de dados, uso de cache ou diferencas entre execucoes de treinamento.

## Modelo Treinado

O repositorio inclui `model.keras`, o modelo Keras final treinado a partir do pipeline CRNN.

Esse arquivo pode ser usado para inferencia sem treinar a rede novamente, desde que novos audios passem pelas mesmas etapas de pre-processamento usadas no notebook: carregamento do audio, remocao de silencio, segmentacao em janelas de 3 segundos, extracao de caracteristicas, normalizacao e ajuste do tensor de entrada.

## Como Executar

O notebook foi preparado para execucao no Google Colab.

Configuracao recomendada:

1. Abra `Redes_Neurais_Audio.ipynb` ou `Redes_Neurais_Áudio.ipynb` no Google Colab.
2. Ative a GPU: `Ambiente de execucao > Alterar tipo de ambiente > T4 GPU`.
3. Baixe o dataset do Kaggle.
4. Envie o dataset para o Google Drive.
5. Organize os arquivos assim:

```text
Google Drive/
└── Atividade Audio/
    ├── Metadata_Train.csv
    ├── Metadata_Test.csv
    ├── Train/
    └── Test/
```

6. Execute todas as celulas em ordem.

## Tecnologias

- Python
- TensorFlow / Keras
- Librosa
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab

## Aprendizados

Este projeto mostrou que a qualidade dos dados e tao importante quanto a arquitetura do modelo. Corrigir rotulos incorretos, balancear classes, remover silencio e transformar audio em caracteristicas significativas impactou diretamente a performance.

O principal aprendizado tecnico foi que a classificacao de instrumentos depende nao so do conteudo de frequencia, mas tambem do comportamento temporal. Guitarra, piano, violino e bateria podem compartilhar regioes de frequencia, mas cada um evolui de forma diferente ao longo do tempo.
