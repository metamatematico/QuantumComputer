#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install python-louvain')



# In[2]:


get_ipython().system('pip install markov_clustering')


# In[3]:


get_ipython().system('pip install --upgrade networkx')


# In[4]:


get_ipython().system('pip install networkx matplotlib numpy python-louvain')


# In[5]:


get_ipython().system('pip install seaborn')


# In[ ]:





# In[9]:


import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import pandas as pd

def generar_subgrafo_por_tipo(board_matrix, tipo):
    """
    Genera un subgrafo de NetworkX que contiene los nodos del tipo especificado.
    
    Parámetros:
    board_matrix (list of list of int): Matriz del tablero de Go donde los valores son 1 para blancas, -1 para negras y 0 para vacías.
    tipo (int): El tipo de nodo para el cual se va a generar el subgrafo (1 para blancas, -1 para negras, 0 para vacías).

    Retorna:
    subgraph (networkx.Graph): Subgrafo que contiene los nodos del tipo especificado.
    """
    size = len(board_matrix)
    graph = nx.grid_2d_graph(size, size)
    
    subgraph = nx.Graph()
    for i in range(size):
        for j in range(size):
            if board_matrix[i][j] == tipo:
                subgraph.add_node((i, j))
                for neighbor in graph.neighbors((i, j)):
                    if board_matrix[neighbor[0]][neighbor[1]] == tipo:
                        subgraph.add_edge((i, j), neighbor)
    
    return subgraph

def centralidades_por_tipo(board_matrix, tipo):
    """
    Calcula las centralidades armónica, de grado e intermediación para un tipo específico.

    Parámetros:
    board_matrix (list of list of int): Matriz del tablero de Go.
    tipo (int): El tipo de los nodos para los que se va a calcular las centralidades (1 para blancas, -1 para negras, 0 para vacías).

    Retorna:
    tuple: Contiene tres diccionarios con las centralidades armónica, de grado e intermediación.
    """
    subgraph = generar_subgrafo_por_tipo(board_matrix, tipo)
    
    harmonic_centrality = nx.harmonic_centrality(subgraph)
    degree_centrality = nx.degree_centrality(subgraph)
    betweenness_centrality = nx.betweenness_centrality(subgraph)
    
    visualizar_centralidades(subgraph, harmonic_centrality, degree_centrality, betweenness_centrality, tipo)
    
    return harmonic_centrality, degree_centrality, betweenness_centrality

def visualizar_centralidades(subgraph, harmonic_centrality, degree_centrality, betweenness_centrality, tipo):
    """
    Visualiza las centralidades con colores en función de los valores para un tipo específico.

    Parámetros:
    subgraph (networkx.Graph): Subgrafo de los nodos del tipo especificado.
    harmonic_centrality (dict): Diccionario con las centralidades armónicas.
    degree_centrality (dict): Diccionario con las centralidades de grado.
    betweenness_centrality (dict): Diccionario con las centralidades de intermediación.
    tipo (int): El tipo de los nodos visualizados (1 para blancas, -1 para negras, 0 para vacíos).
    """
    centralities = {
        'Harmonic Centrality': harmonic_centrality,
        'Degree Centrality': degree_centrality,
        'Betweenness Centrality': betweenness_centrality
    }
    
    for centrality_name, centrality in centralities.items():
        visualizar_subgrafo(subgraph, f"{centrality_name} in {get_node_type(tipo)}", centrality_name, centrality)

def visualizar_subgrafo(subgraph, title, centrality_name=None, centrality_values=None):
    """
    Visualiza un subgrafo con opciones de título y valores de centralidad.
    
    Parámetros:
    subgraph (networkx.Graph): Subgrafo a visualizar.
    title (str): Título del gráfico.
    centrality_name (str): Nombre de la centralidad (opcional).
    centrality_values (dict): Valores de centralidad para colorear los nodos (opcional).
    """
    pos = {(x, y): (y, -x) for x, y in subgraph.nodes()}
    
    plt.figure(figsize=(12, 10))
    
    if centrality_values:
        centrality_values_list = np.array(list(centrality_values.values()))
        norm = plt.Normalize(vmin=centrality_values_list.min(), vmax=centrality_values_list.max())
        cmap = cm.ScalarMappable(norm=norm, cmap='coolwarm')
        node_colors = [cmap.to_rgba(centrality_values[node]) for node in subgraph.nodes()]
        nx.draw(subgraph, pos, with_labels=False, node_color=node_colors, node_size=700, edge_color='gray')
        plt.colorbar(cmap, ax=plt.gca(), label=centrality_name)
        
        labels = {node: f'{centrality_values[node]:.2f}' for node in subgraph.nodes()}
        nx.draw_networkx_labels(subgraph, pos, labels, font_size=14, font_color='black', bbox=dict(facecolor='white', edgecolor='none', boxstyle='round,pad=0.3'))
        
        plt.suptitle("Colors indicate centrality: Blue = low, Red = high.", fontsize=14, color='blue')
    else:
        nx.draw(subgraph, pos, with_labels=True, node_color='lightblue', node_size=700, edge_color='gray', font_color='black', font_size=14)
    
    plt.title(title, fontsize=20)
    plt.show()

def get_node_type(tipo):
    """
    Retorna una cadena que describe el tipo de nodo.
    
    Parámetros:
    tipo (int): El tipo de nodo (1 para blancas, -1 para negras, 0 para vacías).
    
    Retorna:
    str: Descripción del tipo de nodo.
    """
    return "White Stones" if tipo == 1 else "Black Stones" if tipo == -1 else "Empty Spaces"

def analizar_tablero(board_matrix):
    """
    Realiza un análisis completo del tablero de Go.
    
    Parámetros:
    board_matrix (list of list of int): Matriz del tablero de Go.
    """
    for tipo in [-1, 1, 0]:
        print(f"\nAnálisis para {get_node_type(tipo)}:")
        subgrafo = generar_subgrafo_por_tipo(board_matrix, tipo)
        visualizar_subgrafo(subgrafo, f"Subgrafo de {get_node_type(tipo)}")
        
        harmonic, degree, betweenness = centralidades_por_tipo(board_matrix, tipo)
        
        print(f"Top 3 nodos por centralidad armónica: {sorted(harmonic.items(), key=lambda x: x[1], reverse=True)[:3]}")
        print(f"Top 3 nodos por centralidad de grado: {sorted(degree.items(), key=lambda x: x[1], reverse=True)[:3]}")
        print(f"Top 3 nodos por centralidad de intermediación: {sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:3]}")

# Ejemplo de uso:
board_matrix = [
    [ 0, -1, -1, -1,  1, -1,  0, -1, -1],
    [-1 , 0, -1, -1,  1, 1,  -1, -1,  0],
    [-1, -1,  1, -1,  1,  1,  0, -1,  0],
    [ 1,  1,  1,  0,  1,  1,  1, -1,  0],
    [ 1,  0,  1,  1,  0,  1,  1, -1, -1],
    [ 1,  1, -1,  1,  1,  1, -1,  1,  1],
    [ 1,  1, -1,  -1, - 1, -1, -1,  1,  0],
    [ 1, -1, -1,  0, -1,  0, -1,  1,  1],
    [ 0, -1,  0,  0, -1,  0, -1,  1,  0]
]

analizar_tablero(board_matrix)


# In[10]:


import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import pandas as pd
import dwave_networkx as dnx
from dwave.system import DWaveSampler, EmbeddingComposite
import itertools

class GoGraphRepresentations:
    def __init__(self, board_matrix):
        self.board = np.array(board_matrix)
        self.size = self.board.shape[0]
        self.fgr = self.create_fgr()
        self.cfg = None

    def create_fgr(self):
        """Create Full Graph Representation from the board matrix"""
        fgr = nx.grid_2d_graph(self.size, self.size)
        for i in range(self.size):
            for j in range(self.size):
                fgr.nodes[(i, j)]['color'] = self.board[i, j]
        return fgr

    def create_cfg(self):
        """Create Common Fate Graph from FGR"""
        self.cfg = self.fgr.copy()
        changed = True
        while changed:
            changed = False
            for node in list(self.cfg.nodes()):
                for neighbor in list(self.cfg.neighbors(node)):
                    if (self.cfg.nodes[node]['color'] == self.cfg.nodes[neighbor]['color'] and
                        self.cfg.nodes[node]['color'] != 0):
                        self.cfg = nx.contracted_nodes(self.cfg, node, neighbor, self_loops=False)
                        changed = True
                        break
                if changed:
                    break

        # Count the number of stones each node represents
        for node in self.cfg.nodes():
            self.cfg.nodes[node]['count'] = sum(1 for n in self.fgr.nodes() if self.fgr.nodes[n].get('contraction', n) == node)

    def visualize_graph(self, graph, title):
        """Visualize a graph"""
        pos = {(x, y): (y, -x) for x, y in graph.nodes()}
        colors = [graph.nodes[node].get('color', 0) for node in graph.nodes()]
        color_map = {-1: 'black', 1: 'white', 0: 'lightgray'}
        node_colors = [color_map[color] for color in colors]
        labels = {node: f"{node} | {graph.nodes[node].get('count', 1)}" for node in graph.nodes()}

        plt.figure(figsize=(10, 10))
        nx.draw(graph, pos, node_color=node_colors, with_labels=True, labels=labels, node_size=300)
        plt.title(title)
        plt.show()

    def print_board(self):
        """Print the board state as an ASCII representation"""
        print("  A B C D E F G H J")
        print(" +---------------+")
        for i in range(self.size):
            row = f"{9-i}|"
            for j in range(self.size):
                if self.board[i, j] == -1:
                    row += "● "
                elif self.board[i, j] == 1:
                    row += "○ "
                else:
                    row += ". "
            row += f"|{9-i}"
            print(row)
        print(" +---------------+")
        print("  A B C D E F G H J")

def centralidades_por_tipo_dwave(board_matrix, tipo_piedra):
    # Create a graph from the adjacency matrix
    G = nx.from_numpy_array(np.array(board_matrix))

    # Add the 'tipo_piedra' attribute to each node in the graph
    nx.set_node_attributes(G, {n: board_matrix[n][n] for n in G.nodes}, 'tipo_piedra')

    # Filter the graph to include only nodes of the specified type
    subgraph = nx.subgraph_view(G, filter_node=lambda n: G.nodes[n]['tipo_piedra'] == tipo_piedra)

    # Calculate the centralities
    harmonic = nx.harmonic_centrality(subgraph)
    degree = nx.degree_centrality(subgraph)
    betweenness = nx.betweenness_centrality(subgraph)

    return harmonic, degree, betweenness

def generar_subgrafo_por_tipo(board_matrix, tipo_piedra):
    # Create a graph from the adjacency matrix
    G = nx.from_numpy_array(np.array(board_matrix))

    # Add the 'tipo_piedra' attribute to each node in the graph
    nx.set_node_attributes(G, {n: board_matrix[n][n] for n in G.nodes}, 'tipo_piedra')

    # Filter the graph to include only nodes of the specified type
    subgraph = nx.subgraph_view(G, filter_node=lambda n: G.nodes[n]['tipo_piedra'] == tipo_piedra)

    return subgraph

def resolver_problema_dwave(subgraph):
    # Configuración del solver D-Wave
    solver_type = 'Advantage2_prototype2.3'
    dwave_token = "DEV-951435db241ce06d7f8f8ce960e5c44c5475f72d"
    solver = DWaveSampler(solver=solver_type, token=dwave_token)
    sampler = EmbeddingComposite(solver)

    # Establecer el sampler predeterminado
    dnx.set_default_sampler(sampler)

    results = {}

    # Encontrar el conjunto independiente máximo usando D-Wave
    results['max_independent_set'] = dnx.maximum_independent_set(subgraph)

    # Encontrar el conjunto dominante mínimo usando NetworkX (no disponible en dnx)
    results['min_dominating_set'] = nx.dominating_set(subgraph)

    # Encontrar el clique máximo usando D-Wave
    results['max_clique'] = dnx.maximum_clique(subgraph)

    # Resolver el problema del viajante (TSP) usando D-Wave
    # Nota: dnx.traveling_salesman devuelve un ciclo, no un camino
    tsp_cycle = dnx.traveling_salesman(subgraph)
    # Convertir el ciclo en un camino eliminando el último nodo (que es igual al primero)
    results['tsp'] = tsp_cycle[:-1] if tsp_cycle else []

    return results

def visualizar_grafo(G, title):
    # Draw the graph
    pos = nx.spring_layout(G)
    nx.draw_networkx_nodes(G, pos)
    nx.draw_networkx_edges(G, pos)
    nx.draw_networkx_labels(G, pos)
    plt.title(title)
    plt.show()

def visualizar_centralidades(G, centralidades, title):
    # Draw the graph with centrality values as node colors
    pos = nx.spring_layout(G)
    nx.draw_networkx_nodes(G, pos, node_color=list(centralidades.values()), cmap=plt.cm.Reds)
    nx.draw_networkx_edges(G, pos)
    nx.draw_networkx_labels(G, pos)
    plt.title(title)
    plt.show()

def visualizar_optimizacion(G, solucion, title):
    pos = nx.spring_layout(G)
    nx.draw_networkx_nodes(G, pos)
    nx.draw_networkx_edges(G, pos, alpha=0.2)  # Draw all edges with low alpha

    if isinstance(solucion, (set, list)):
        # If solution is a set or list of nodes (e.g., for max_clique)
        nx.draw_networkx_nodes(G, pos, nodelist=solucion, node_color='r')
        # Draw edges between nodes in the solution
        solution_edges = list(itertools.combinations(solucion, 2))
        nx.draw_networkx_edges(G, pos, edgelist=solution_edges, edge_color='r', width=2)
    else:
        # If solution is already a list of edges (e.g., for TSP)
        nx.draw_networkx_edges(G, pos, edgelist=solucion, edge_color='r', width=2)

    nx.draw_networkx_labels(G, pos)
    plt.title(title)
    plt.show()

# Main execution
if __name__ == "__main__":
    # Example board matrix
    board_matrix = [
        [ 0, -1, -1, -1,  1, -1,  0, -1, -1],
        [-1 , 0, -1, -1,  1, -1,  1, -1,  0],
        [-1, -1,  1, -1,  1,  1,  0, -1,  0],
        [ 1,  1,  1,  0,  1,  1,  1, -1,  0],
        [ 1,  0,  1,  1,  0,  1,  1, -1, -1],
        [ 1,  1, -1,  1,  1,  1, -1,  1,  1],
        [ 1,  1, -1,  -1, - 1, -1, -1,  1,  0],
        [ 1, -1, -1,  0, -1,  0, -1,  1,  1],
        [ 0, -1,  0,  0, -1,  0, -1,  1,  0]
    ]

    # Create GoGraphRepresentations instance with the board matrix
    go_graphs = GoGraphRepresentations(board_matrix)

    # Print the board state as an ASCII representation
    print("Board state (ASCII representation):")
    go_graphs.print_board()

    # Visualize FGR
    go_graphs.visualize_graph(go_graphs.fgr, "Full Graph Representation (FGR)")

    # Create and visualize CFG
    go_graphs.create_cfg()
    go_graphs.visualize_graph(go_graphs.cfg, "Common Fate Graph (CFG)")

    # Calculate and visualize centralities for white stones (1) using NetworkX
    print("Centralidades para las piedras blancas (usando NetworkX):")
    harmonic_blanca, degree_blanca, betweenness_blanca = centralidades_por_tipo_dwave(board_matrix, 1)
    print("Harmonic centrality:", harmonic_blanca)
    print("Degree centrality:", degree_blanca)
    print("Betweenness centrality:", betweenness_blanca)

    # Visualize the centralities
    subgraph_blanca = generar_subgrafo_por_tipo(board_matrix, 1)
    visualizar_centralidades(subgraph_blanca, harmonic_blanca, "Harmonic Centrality - White Stones")
    visualizar_centralidades(subgraph_blanca, degree_blanca, "Degree Centrality - White Stones")
    visualizar_centralidades(subgraph_blanca, betweenness_blanca, "Betweenness Centrality - White Stones")

    # Solve optimization problems for white stones using D-Wave and NetworkX
    response_blanca = resolver_problema_dwave(subgraph_blanca)
    print("Respuesta del solver D-Wave y NetworkX para las piedras blancas:")
    print(response_blanca)

    # Visualize the optimization results
    visualizar_optimizacion(subgraph_blanca, response_blanca['max_independent_set'], "Max Independent Set - White Stones")
    visualizar_optimizacion(subgraph_blanca, response_blanca['min_dominating_set'], "Min Dominating Set - White Stones")
    visualizar_optimizacion(subgraph_blanca, response_blanca['max_clique'], "Max Clique - White Stones")
    visualizar_optimizacion(subgraph_blanca, response_blanca['tsp'], "TSP - White Stones")

    # Repeat the process for black stones (-1) and empty spaces (0)
    # (Code for black stones and empty spaces analysis is similar to the white stones analysis above)

    print("Analysis complete.")


# In[ ]:




