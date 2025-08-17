"""Gossip network topology"""

import random
import networkx as nx
from typing import List, Dict, Set


class NetworkTopology:
    """Network topology for gossip"""
    
    def __init__(self, node_ids: List[str], k: int = 3, topology_type: str = 'k_regular'):
        self.node_ids = node_ids
        self.k = k
        self.topology_type = topology_type
        self.graph = None
        self.adjacency_list = {}
        
        self._create_topology()
    
    def _create_topology(self) -> None:
        """Create topology"""
        n = len(self.node_ids)
        
        if self.topology_type == 'k_regular':
            # k-regular graph
            self.graph = nx.random_regular_graph(self.k, n)
            
        elif self.topology_type == 'ring':
            # ring
            self.graph = nx.cycle_graph(n)
            
        elif self.topology_type == 'small_world':
            # small-world (Watts-Strogatz)
            self.graph = nx.watts_strogatz_graph(n, self.k, 0.3)
            
        else:
            raise ValueError(f"Unknown topology type: {self.topology_type}")
        
        # build adjacency list
        self.adjacency_list = {}
        for i, node_id in enumerate(self.node_ids):
            neighbors_idx = list(self.graph.neighbors(i))
            self.adjacency_list[node_id] = [self.node_ids[idx] for idx in neighbors_idx]
    
    def get_neighbors(self, node_id: str) -> List[str]:
        """Get node neighbors"""
        return self.adjacency_list.get(node_id, [])
    
    def get_all_edges(self) -> List[tuple[str, str]]:
        """Get all edges"""
        edges = []
        for node_id, neighbors in self.adjacency_list.items():
            for neighbor in neighbors:
                if (neighbor, node_id) not in edges:  # no duplicates
                    edges.append((node_id, neighbor))
        return edges
    
    def get_network_stats(self) -> Dict[str, float]:
        """Network stats"""
        return {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'avg_degree': 2 * self.graph.number_of_edges() / self.graph.number_of_nodes(),
            'clustering_coefficient': nx.average_clustering(self.graph),
            'is_connected': nx.is_connected(self.graph)
        }