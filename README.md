# The Thesis Explorer

An interactive app for exploring 8,002 British doctoral theses from EThOS. It shows how different text representations and clustering algorithms group the theses, and how close those groups come to the subjects librarians assigned using the Dewey Decimal Classification.

Built on Reades and Williams, "Clustering and Visualising Documents using Word Embeddings", *Programming Historian* (2023), https://doi.org/10.46430/phen0111

Live app: https://thesis-clustering.streamlit.app

## What is inside

The app has five tabs:

- **About** describes the dataset, the Dewey classes and where the data comes from.
- **Map** shows every thesis on a 2D UMAP map. You can choose a representation, an algorithm and a number of clusters, and see the typical words of each cluster.
- **Search** finds the theses closest to a topic or an abstract typed in, using TF-IDF. The results can be downloaded as a CSV reading list.
- **Quiz** shows a random abstract and asks you to guess its library group, while a nearest-neighbour model guesses too.
- **Results** compares all clusterings with the library groups using ARI, NMI, majority accuracy, one-to-one accuracy and silhouette.

## How it was built

The project starts from the Programming Historian lesson by Reades and Williams (2023), which clusters thesis abstracts with doc2vec, UMAP and hierarchical clustering. We repeated that experiment and extended it with:

- two more representations, TF-IDF with SVD and Sentence-BERT, next to the doc2vec and GloVe vectors that come with the dataset
- three more clustering algorithms: k-means, Gaussian mixture and HDBSCAN
- more metrics, including one-to-one accuracy