#!/usr/bin/env python
# coding: utf-8

# # # Análisis de Representaciones de Grafos en el Juego de Go
# 
# Este código implementa una clase `GoGraphRepresentations` que analiza diferentes representaciones de grafos para un tablero de Go, y utiliza el sistema de computación cuántica D-Wave para resolver problemas de optimización en estos grafos.
# 
# ## Importaciones y Dependencias
# 
# El código utiliza las siguientes bibliotecas:
# - `dwave_networkx`: Para algoritmos de optimización cuántica
# - `dwave.system`: Para interactuar con el sistema D-Wave
# - `networkx`: Para la creación y manipulación de grafos
# - `matplotlib.pyplot`: Para la visualización de grafos
# - `numpy`: Para operaciones con matrices
# - `pandas`: Para la creación de tablas de resultados
# 
# ## Clase GoGraphRepresentations
# 
# ### Inicialización
# 
# La clase se inicializa con una matriz que representa el tablero de Go. Crea automáticamente la representación de grafo completo (FGR) al instanciarse.
# 
# ### Métodos principales
# 
# 1. `create_fgr()`: Crea la representación de grafo completo (Full Graph Representation) del tablero.
# 2. `create_cfg()`: Crea el grafo de destino común (Common Fate Graph) a partir del FGR.
# 3. `create_rsf()`: Crea el grafo de flujo de piedras reducido (Reduced Stone Flow Graph) basado en el FGR.
# 4. `visualize_graph()`: Visualiza un grafo dado usando matplotlib.
# 5. `print_graph_info()`: Imprime información básica sobre un grafo y lo visualiza.
# 6. `solve_problem_dwave()`: Resuelve problemas de optimización (Max-Cut, Vertex Cover, Independent Set) usando el sistema D-Wave.
# 
# ### Métodos de verificación
# 
# - `verify_max_cut()`: Verifica la solución del problema Max-Cut.
# - `verify_vertex_cover()`: Verifica la solución del problema Vertex Cover.
# - `verify_independent_set()`: Verifica la solución del problema Independent Set.
# 
# ## Flujo principal del código
# 
# 1. Se define una matriz que representa un tablero de Go.
# 2. Se crea una instancia de `GoGraphRepresentations` con esta matriz.
# 3. Se generan y visualizan las tres representaciones de grafos (FGR, CFG, RSF).
# 4. Se resuelven problemas de optimización (Max-Cut, Vertex Cover, Independent Set) en cada representación usando D-Wave.
# 5. Los resultados se almacenan y se presentan en una tabla comparativa usando pandas.
# 
# ## Notas importantes
# 
# - El código utiliza un token de D-Wave para acceder al sistema de computación cuántica.
# - Se emplea el solver 'Advantage_system4.1' de D-Wave para los cálculos.
# - Los resultados incluyen la solución obtenida y si esta ha sido verificada correctamente.
# 
# Este código proporciona una herramienta poderosa para analizar diferentes representaciones de grafos en el juego de Go y resolver problemas de optimización en estos grafos utilizando computación cuántica.

# In[1]:


import dwave_networkx as dnx
from dwave.system import DWaveSampler, EmbeddingComposite
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

class GoGraphRepresentations:
    def __init__(self, board_matrix):
        self.board = np.array(board_matrix)
        self.size = self.board.shape[0]
        self.fgr = self.create_fgr()
        self.cfg = None
        self.rsf = None

    def create_fgr(self):
        """Create Full Graph Representation from the board matrix"""
        fgr = nx.grid_2d_graph(self.size, self.size)
        for i in range(self.size):
            for j in range(self.size):
                fgr.nodes[(i, j)]['color'] = self.board[i, j]
        return fgr

    def create_cfg(self):
        """Create Common Fate Graph (CFG) from FGR"""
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

    def create_rsf(self):
        """Create Reduced Stone Flow Graph (RSF) based on FGR"""
        self.rsf = self.fgr.copy()
        for node in list(self.rsf.nodes()):
            if self.rsf.nodes[node]['color'] == 0:
                self.rsf.remove_node(node)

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

    def print_graph_info(self, graph, graph_name):
        """Print basic information about the graph"""
        print(f"\n{graph_name} Information:")
        print(f"Number of nodes: {len(graph.nodes())}")
        print(f"Number of edges: {len(graph.edges())}")
        self.visualize_graph(graph, graph_name)

    def solve_problem_dwave(self, graph, graph_name, problem):
        """Solve a problem (Max-Cut, Vertex Cover, Independent Set) using D-Wave on a given graph"""
        solver_type = 'Advantage_system4.1'  # Mejor solver basado en qubits
        dwave_token = "DEV-951435db241ce06d7f8f8ce960e5c44c5475f72d"  # Reemplaza con tu token

        try:
            sampler = EmbeddingComposite(DWaveSampler(solver=solver_type, token=dwave_token))
            print(f"Connected to D-Wave solver: {solver_type}")

            # Resolver el problema específico
            if problem == 'max_cut':
                solution = dnx.maximum_cut(graph, sampler)
                print(f"Max-Cut solution for {graph_name}: {solution}")
                verified = self.verify_max_cut(graph, solution)
            elif problem == 'vertex_cover':
                solution = dnx.min_vertex_cover(graph, sampler)
                print(f"Vertex Cover solution for {graph_name}: {solution}")
                verified = self.verify_vertex_cover(graph, solution)
            elif problem == 'independent_set':
                solution = dnx.maximum_weighted_independent_set(graph, sampler)
                print(f"Independent Set solution for {graph_name}: {solution}")
                verified = self.verify_independent_set(graph, solution)
            else:
                raise ValueError("Problema no válido. Usa 'max_cut', 'vertex_cover' o 'independent_set'.")

            return solution, verified
        except Exception as e:
            print(f"Error connecting to D-Wave or solving problem: {e}")
            return None, False

    def verify_max_cut(self, graph, cut_solution):
        """Verifica que el conjunto de nodos de Max-Cut esté bien separado"""
        cut_edges = 0
        for u, v in graph.edges():
            if (u in cut_solution) != (v in cut_solution):  # Asegurar que u y v están en diferentes subconjuntos
                cut_edges += 1
        total_edges = graph.number_of_edges()
        print(f"Max-Cut Verification: Cut {cut_edges}/{total_edges} edges.")
        return cut_edges == total_edges

    def verify_vertex_cover(self, graph, vertex_cover):
        """Verifica que cada arista esté cubierta por al menos un nodo"""
        for u, v in graph.edges():
            if u not in vertex_cover and v not in vertex_cover:
                print(f"Vertex Cover failed: Edge ({u}, {v}) is not covered.")
                return False
        print("Vertex Cover is valid.")
        return True

    def verify_independent_set(self, graph, independent_set):
        """Verifica que ningún nodo en el conjunto independiente esté conectado entre sí"""
        for u, v in graph.edges():
            if u in independent_set and v in independent_set:
                print(f"Independent Set failed: Nodes ({u}, {v}) are connected but both are in the set.")
                return False
        print("Independent Set is valid.")
        return True

# Definir el tablero de Go
board_matrix = [
    [0, -1, -1,  -1,  1, -1, 0,  -1,  -1],
    [-1,  0,  -1, -1,  1, 1,  -1,  -1, 0],
    [-1, -1,  1,  -1,  1,  1, 0,  -1, 0],
    [ 1,  1,  1,  0,  1,  1,  1, -1, 0],
    [ 1,  0,  1,  1,  0,  1,  1,  -1, -1],
    [ 1,  1,  -1,  1,  1,  1,  -1, 1, 1],
    [1,  1, -1,  -1,  -1, -1, -1, 1, 0],
    [1, -1, -1,  0, -1, 0,  -1, 1,  1],
    [ 0, -1,  0, 0, -1,  0,  -1,  1,  0]
]

# Crear una instancia de GoGraphRepresentations con la matriz del tablero
go_graphs = GoGraphRepresentations(board_matrix)

# Crear y visualizar las representaciones gráficas
go_graphs.print_graph_info(go_graphs.fgr, "Full Graph Representation (FGR)")
go_graphs.create_cfg()
go_graphs.print_graph_info(go_graphs.cfg, "Common Fate Graph (CFG)")
go_graphs.create_rsf()
go_graphs.print_graph_info(go_graphs.rsf, "Reduced Stone Flow Graph (RSF)")

# Almacenar resultados y verificaciones
resultados = []

# Resolver problemas de optimización usando D-Wave en las diferentes representaciones
problems = ['max_cut', 'vertex_cover', 'independent_set']
graphs = [('FGR', go_graphs.fgr), ('CFG', go_graphs.cfg), ('RSF', go_graphs.rsf)]

for problem in problems:
    for graph_name, graph in graphs:
        solution, verified = go_graphs.solve_problem_dwave(graph, graph_name, problem)
        resultados.append({
            "Grafo": graph_name,
            "Problema": problem,
            "Solución": solution,
            "Verificado": "Sí" if verified else "No"
        })

# Crear una tabla comparativa de los resultados
df_resultados = pd.DataFrame(resultados)

# Mostrar la tabla comparativa usando pandas
print("Comparación de Resultados D-Wave:")
print(df_resultados)


# In[ ]:




