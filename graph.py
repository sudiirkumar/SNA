import pandas as pd

class Node:
    def __init__(self, node_id, node_type, timestamp, username = '_NA_', location = '_NA_', content='_NA_', group_name = '_NA_', topic = '_NA_', community_id = 1):
        self.node_type = node_type
        self.node_id = node_id
        self.timestamp = timestamp
        self.username = username
        self.location = location
        self.content = content
        self.group_name = group_name
        self.topic = topic
        self.adj_list = []
        self.community_id = community_id
    
class Graph:
    def __init__(self, node_file, edge_file):
        nodes_df = pd.read_csv(node_file)
        self.communities = set()
        self.nodes = {}
        # Clean up _NA_ values: treat as None
        def clean_val(val):
            return None if pd.isna(val) or str(val).strip() == '_NA_' else val

        self.node_ids = list(nodes_df['node_id'])
        for _, row in nodes_df.iterrows():
            node_id = row['node_id']
            node_type = row['node_type']
            timestamp = clean_val(row['join_timestamp'])
            username = clean_val(row['username'])
            location = clean_val(row['location'])
            content = clean_val(row['content'])
            group_name = clean_val(row['group_name'])
            topic = clean_val(row['topic'])
            community_id = 1
            if 'community_id' in nodes_df.columns:
                community_id = row['community_id']
                self.communities.add(community_id)
            node = Node(node_id, node_type, timestamp, username, location, content, group_name, topic, community_id)
            self.nodes[node_id] = node

        # Map node_id to index for adjacency matrix
        self.node_id_to_idx = {nid: idx for idx, nid in enumerate(self.node_ids)}
        n = len(self.node_ids)
        self.adj_mat = [[0 for _ in range(n)] for _ in range(n)]

        # Load edges and build adj_list and adj_mat
        self.edges_df = pd.read_csv(edge_file)
        for _, row in self.edges_df.iterrows():
            src = row['source_id']
            tgt = row['target_id']
            # Add to adjacency list
            if src in self.nodes:
                self.nodes[src].adj_list.append(tgt)
            # Add to adjacency matrix
            if src in self.node_id_to_idx and tgt in self.node_id_to_idx:
                i = self.node_id_to_idx[src]
                j = self.node_id_to_idx[tgt]
                self.adj_mat[i][j] = 1
    
    def draw_graph(self, layout_type='spring', node_size=100, with_labels=False, font_size=8):
        """
        Draws the graph using networkx and matplotlib, coloring nodes by community.
        """
        try:
            import networkx as nx
            import matplotlib.pyplot as plt
        except ImportError:
            print("Please install networkx and matplotlib: pip install networkx matplotlib")
            return

        # Use DiGraph for directed graph
        G = nx.DiGraph() 
        
        # Add nodes
        G.add_nodes_from(self.node_ids)
        
        # Add edges from the dataframe
        edges = []
        for _, row in self.edges_df.iterrows():
            if row['source_id'] in self.nodes and row['target_id'] in self.nodes:
                edges.append((row['source_id'], row['target_id']))
        G.add_edges_from(edges)

        # Get colors for communities
        if not self.communities:
            print("Warning: Communities not found. Drawing all nodes with one color.")
            print("Run a community detection method (e.g., find_communities_louvain()) first for colored nodes.")
            node_colors = 'skyblue'
        else:
            # Create a color map: one color for each community
            num_communities = len(self.communities)
            # 'tab20' is a good colormap for categorical data
            cmap = plt.cm.get_cmap('tab20', num_communities) 
            comm_to_idx = {comm_id: i for i, comm_id in enumerate(sorted(list(self.communities)))}
            
            node_colors = []
            for node in G.nodes():
                comm_id = self.nodes[node].community_id
                color_idx = comm_to_idx.get(comm_id, 0) # Default to first color if somehow missing
                node_colors.append(cmap(color_idx))

        # Choose a layout
        if layout_type == 'spring':
            pos = nx.spring_layout(G, k=0.15, iterations=20)
        elif layout_type == 'circular':
            pos = nx.circular_layout(G)
        elif layout_type == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(G)
        else:
            pos = nx.spring_layout(G)

        # Draw the graph
        plt.figure(figsize=(15, 15))
        nx.draw(G, 
                pos, 
                node_color=node_colors, 
                node_size=node_size, 
                with_labels=with_labels, 
                font_size=font_size,
                font_weight='bold',
                arrows=True,
                alpha=0.8,
                edge_color='#AAAAAA')
        plt.title("Graph Visualization (Nodes Colored by Community)", size=20)
        plt.show()

    def plot_degree_distribution(self):
        """
        Plots the degree distribution of the graph as a bar chart.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("Please install matplotlib: pip install matplotlib")
            return
            
        dist = self.degree_distribution()
        if not dist:
            print("No degree distribution to plot.")
            return

        degrees = sorted(dist.keys())
        counts = [dist[d] for d in degrees]

        plt.figure(figsize=(12, 7))
        plt.bar(degrees, counts, color='skyblue', width=0.8)
        plt.title("Node Degree Distribution", size=16)
        plt.xlabel("Degree", size=12)
        plt.ylabel("Number of Nodes (Count)", size=12)
        
        # Often, degree distributions are best viewed on a log-log scale
        # You can uncomment these lines to try it
        # plt.xscale('log')
        # plt.yscale('log')
        
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.show()

    def plot_community_distribution(self):
        """
        Plots the distribution of node counts across detected communities.
        """
        try:
            import matplotlib.pyplot as plt
            from collections import Counter
        except ImportError:
            print("Please install matplotlib: pip install matplotlib")
            return

        if not self.communities or len(self.communities) <= 1:
            print("No communities found or only one community.")
            print("Run a community detection method (e.g., find_communities_louvain()) first.")
            return

        # Count nodes in each community
        community_ids = [self.nodes[nid].community_id for nid in self.node_ids]
        counts = Counter(community_ids)
        
        # Sort for plotting
        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        comm_labels = [str(c[0]) for c in sorted_counts]
        sizes = [c[1] for c in sorted_counts]
        
        plt.figure(figsize=(12, 7))
        # Create a color map for the communities
        colors = plt.cm.get_cmap('tab20', len(comm_labels))
        plt.bar(comm_labels, sizes, color=[colors(i) for i in range(len(comm_labels))])
        
        plt.title("Node Distribution by Community", size=16)
        plt.xlabel("Community ID", size=12)
        plt.ylabel("Number of Nodes (Size)", size=12)
        if len(comm_labels) > 20:
            plt.xticks(rotation=90, size=8) # Rotate labels if there are many communities
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.show()
    
    def degree(self, node_id=None):
        """Returns the degree of a node (sum of indegree and outdegree) or a dict for all nodes if node_id is None."""
        return self.indegree(node_id) + self.outdegree(node_id) if node_id else {nid: self.indegree(nid) + self.outdegree(nid) for nid in self.node_ids}

    def indegree(self, node_id=None):
        """Returns the indegree of a node or a dict for all nodes if node_id is None."""
        n = len(self.node_ids)
        if node_id:
            idx = self.node_id_to_idx[node_id]
            return sum(self.adj_mat[i][idx] for i in range(n))
        return {nid: sum(self.adj_mat[i][self.node_id_to_idx[nid]] for i in range(n)) for nid in self.node_ids}

    def outdegree(self, node_id=None):
        """Returns the outdegree of a node or a dict for all nodes if node_id is None."""
        n = len(self.node_ids)
        if node_id:
            idx = self.node_id_to_idx[node_id]
            return sum(self.adj_mat[idx][j] for j in range(n))
        return {nid: sum(self.adj_mat[self.node_id_to_idx[nid]][j] for j in range(n)) for nid in self.node_ids}
    
    def density(self):
        n = len(self.node_ids)
        return 0 if n <= 1 else sum(sum(row) for row in self.adj_mat) / (n * (n - 1))
    
    def filter_edges_by_type(self, edge_type):
        filtered = self.edges_df[self.edges_df['edge_type'] == edge_type]
        return list(zip(filtered['source_id'], filtered['target_id']))

    def filter_nodes_by_type(self, node_type):
        """Only return nodes of the given type, and skip any with None or _NA_ for key attributes"""
        return [node_id for node_id, node in self.nodes.items() if node.node_type == node_type and node.username not in (None, '_NA_')]
    
    def degree_distribution(self):
        """Returns a dict mapping degree value to number of nodes with that degree."""
        dist = {}
        for d in self.degree().values():
            dist[d] = dist.get(d, 0) + 1
        return dist
    
    def diameter(self):
        """Returns the diameter of the graph (longest shortest path in the largest connected component)."""
        components = self.connected_components()
        if not components:
            return 0
        giant = max(components, key=len)
        return max((self.path_length(i, j) for i in giant for j in giant if i != j), default=0)
    
    def path_length(self, node1, node2):
        """Returns the shortest path length between node1 and node2 using BFS. Returns -1 if not connected."""
        from collections import deque
        visited = {node1}
        queue = deque([(node1, 0)])
        while queue:
            current, dist = queue.popleft()
            if current == node2:
                return dist
            for neighbor in self.nodes[current].adj_list:
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, dist + 1))
        return -1
    
    # --- Centrality Measures ---
    def degree_centrality(self):
        n = len(self.node_ids)
        return {nid: self.degree(nid) / (n - 1) for nid in self.node_ids}

    def closeness_centrality(self):
        from collections import deque
        n = len(self.node_ids)
        centrality = {}
        for node in self.node_ids:
            visited = {node}
            queue = deque([(node, 0)])
            dists = {node: 0}
            while queue:
                current, dist = queue.popleft()
                for neighbor in self.nodes[current].adj_list:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        dists[neighbor] = dist + 1
                        queue.append((neighbor, dist + 1))
            s = sum(dists.values())
            centrality[node] = (len(dists) - 1) / s if len(dists) > 1 and s > 0 else 0.0
        return centrality

    def betweenness_centrality(self):
        from collections import deque
        n = len(self.node_ids)
        centrality = dict.fromkeys(self.node_ids, 0.0)
        for s in self.node_ids:
            stack = []
            pred = {w: [] for w in self.node_ids}
            sigma = dict.fromkeys(self.node_ids, 0)
            dist = dict.fromkeys(self.node_ids, -1)
            sigma[s] = 1
            dist[s] = 0
            queue = deque([s])
            while queue:
                v = queue.popleft()
                stack.append(v)
                for w in self.nodes[v].adj_list:
                    if dist[w] < 0:
                        queue.append(w)
                        dist[w] = dist[v] + 1
                    if dist[w] == dist[v] + 1:
                        sigma[w] += sigma[v]
                        pred[w].append(v)
            delta = dict.fromkeys(self.node_ids, 0.0)
            while stack:
                w = stack.pop()
                for v in pred[w]:
                    delta[v] += (sigma[v] / sigma[w]) * (1 + delta[w])
                if w != s:
                    centrality[w] += delta[w]
        scale = 1.0 / ((n - 1) * (n - 2)) if n > 2 else 1.0
        return {v: centrality[v] * scale for v in centrality}

    def eigenvector_centrality(self, max_iter=100, tol=1e-6):
        import numpy as np
        n = len(self.node_ids)
        A = np.array(self.adj_mat, dtype=float)
        x = np.ones(n)
        for _ in range(max_iter):
            x_new = A @ x
            x_new_norm = np.linalg.norm(x_new)
            if x_new_norm == 0:
                return {nid: 0.0 for nid in self.node_ids}
            x_new /= x_new_norm
            if np.linalg.norm(x - x_new) < tol:
                break
            x = x_new
        return {nid: float(val) for nid, val in zip(self.node_ids, x)}

    def katz_centrality(self, alpha=0.1, beta=1.0, max_iter=100, tol=1e-6):
        import numpy as np
        n = len(self.node_ids)
        A = np.array(self.adj_mat, dtype=float)
        x = np.ones(n)
        for _ in range(max_iter):
            x_new = alpha * (A @ x) + beta
            if np.linalg.norm(x - x_new) < tol:
                break
            x = x_new
        return {nid: float(val) for nid, val in zip(self.node_ids, x)}

    def pagerank(self, alpha=0.85, max_iter=100, tol=1e-6):
        import numpy as np
        n = len(self.node_ids)
        A = np.array(self.adj_mat, dtype=float)
        out_degree = A.sum(axis=1)
        M = np.zeros_like(A)
        for i in range(n):
            if out_degree[i] > 0:
                M[:, i] = A[i, :] / out_degree[i]
            else:
                M[:, i] = 1.0 / n
        x = np.ones(n) / n
        for _ in range(max_iter):
            x_new = alpha * (M @ x) + (1 - alpha) / n
            if np.linalg.norm(x - x_new, 1) < tol:
                break
            x = x_new
        return {nid: float(val) for nid, val in zip(self.node_ids, x)}

    def hits(self, max_iter=100, tol=1e-6):
        import numpy as np
        n = len(self.node_ids)
        A = np.array(self.adj_mat, dtype=float)
        h = np.ones(n)
        a = np.ones(n)
        for _ in range(max_iter):
            a_new = A.T @ h
            h_new = A @ a_new
            a_new_norm = np.linalg.norm(a_new)
            h_new_norm = np.linalg.norm(h_new)
            if a_new_norm > 0:
                a_new /= a_new_norm
            if h_new_norm > 0:
                h_new /= h_new_norm
            if np.linalg.norm(a - a_new) < tol and np.linalg.norm(h - h_new) < tol:
                break
            a, h = a_new, h_new
        return (
            {nid: float(val) for nid, val in zip(self.node_ids, h)},
            {nid: float(val) for nid, val in zip(self.node_ids, a)}
        )
    
    def connected_components(self):
        """Returns a list of sets, each set is a connected component (undirected, weakly connected for directed)."""
        visited = set()
        components = []
        for node in self.node_ids:
            if node not in visited:
                comp = set()
                stack = [node]
                while stack:
                    n = stack.pop()
                    if n not in comp:
                        comp.add(n)
                        neighbors = set(self.nodes[n].adj_list) | {src for src in self.node_ids if n in self.nodes[src].adj_list}
                        stack.extend(neighbors - comp)
                visited.update(comp)
                components.append(comp)
        return components
    
    def reciprocity(self, edge_types=None):
        """Returns the reciprocity of the graph for directed ties (fraction of edges that are reciprocated).
        Optionally filter by edge_types (list of types)."""
        edges = self.edges_df[self.edges_df['edge_type'].isin(edge_types)] if edge_types else self.edges_df
        edge_set = set((row['source_id'], row['target_id']) for _, row in edges.iterrows())
        reciprocated = sum(1 for (src, tgt) in edge_set if (tgt, src) in edge_set)
        return reciprocated / len(edge_set) if edge_set else 0.0
    
    def transitivity(self):
        """Returns the transitivity of the graph (ratio of triangles to triplets)."""
        triangles = triplets = 0
        for v in self.node_ids:
            neighbors = set(self.nodes[v].adj_list)
            if len(neighbors) < 2:
                continue
            for n1 in neighbors:
                for n2 in neighbors:
                    if n1 != n2:
                        triplets += 1
                        if n2 in self.nodes[n1].adj_list:
                            triangles += 1
        return (triangles / triplets) if triplets > 0 else 0.0
    
    def assortativity(self, attribute):
        """
        Returns the assortativity coefficient for a given node attribute (e.g., location, degree).
        Only works for categorical attributes or degree.
        """
        import collections
        if attribute == 'degree':
            attr = self.degree()
        else:
            attr = {nid: getattr(self.nodes[nid], attribute, None) for nid in self.node_ids}
        edges = [(src, tgt) for src in self.nodes for tgt in self.nodes[src].adj_list]
        if not edges:
            return 0.0
        # Build contingency table
        table = collections.defaultdict(lambda: collections.defaultdict(int))
        for src, tgt in edges:
            a = attr.get(src)
            b = attr.get(tgt)
            table[a][b] += 1
        # Compute probabilities
        total = sum(sum(row.values()) for row in table.values())
        pa = collections.Counter()
        pb = collections.Counter()
        for a in table:
            for b in table[a]:
                pa[a] += table[a][b]
                pb[b] += table[a][b]
        pa = {k: v / total for k, v in pa.items()}
        pb = {k: v / total for k, v in pb.items()}
        # Assortativity formula (Newman 2003)
        num = sum((k == l) * table[k][l] for k in table for l in table[k]) / total
        den = sum(pa[k] * pb.get(k, 0) for k in pa)
        return (num - den) / (1 - den) if (1 - den) != 0 else 0.0
    
    # --- Clustering and Network Properties ---
    def local_clustering(self, node_id, community_id = None):
        """Returns the local clustering coefficient for a node."""
        neighbors = set()
        for x in self.nodes[node_id].adj_list:
            if community_id is None or self.nodes[x].community_id == self.nodes[node_id].community_id:
                neighbors.add(x)
        if len(neighbors) < 2:
            return 0.0
        links = sum(1 for n1 in neighbors for n2 in neighbors if n1 != n2 and n2 in self.nodes[n1].adj_list)
        k = len(neighbors)
        return links / (k * (k - 1)) if k > 1 else 0.0
            
    def filter_nodes_by_type(self, node_type):
        """Returns list of node_ids of given type (User, Post, Group)."""
        return [nid for nid, node in self.nodes.items() if node.node_type == node_type]
    
    def edge_count_by_type(self, edge_type):
        """Returns the number of edges of a given type."""
        return len(self.edges_df[self.edges_df['edge_type'] == edge_type])

    def valid_groups(self):
        """Returns a set of all group names, excluding None or _NA_."""
        return {node.group_name for node in self.nodes.values() if node.group_name not in (None, '_NA_')}

    def valid_topics(self):
        """Returns a set of all topics, excluding None or _NA_."""
        return {node.topic for node in self.nodes.values() if node.topic not in (None, '_NA_')}

    def valid_usernames(self):
        """Returns a set of all usernames, excluding None or _NA_."""
        return {node.username for node in self.nodes.values() if node.username not in (None, '_NA_')}

    def valid_locations(self):
        """Returns a set of all locations, excluding None or _NA_."""
        return {node.location for node in self.nodes.values() if node.location not in (None, '_NA_')}

    def global_clustering(self):
        """Returns the average local clustering coefficient (global clustering coefficient)."""
        coeffs = [self.local_clustering(nid) for nid in self.node_ids]
        return sum(coeffs) / len(coeffs) if coeffs else 0.0

    def permanence(self, node_id = None):
        if node_id:
            deg = self.degree(node_id) // 2
            inside = sum(1 for x in self.nodes[node_id].adj_list if self.nodes[x].community_id == self.nodes[node_id].community_id)
            outside = len(self.nodes[node_id].adj_list) - inside
            cin = self.local_clustering(node_id, community_id=self.nodes[node_id].community_id)
            return (inside / (outside * deg)) - (1 - cin) if outside > 0 and deg > 0 else None
        vals = [v for v in (self.permanence(x) for x in self.node_ids) if v is not None]
        return sum(vals) / len(vals) if vals else None
    
    def modularity(self):
        E = len(self.edges_df) // 2
        mod = 0.0
        for c in self.communities:
            no_of_edges = sum(1 for _, row in self.edges_df.iterrows() 
                            if self.nodes[row['source_id']].community_id == self.nodes[row['target_id']].community_id == c) // 2
            deg = sum(self.degree(k) // 2 for k in self.node_ids if self.nodes[k].community_id == c)
            mod += (no_of_edges / E) - (deg / (2 * E)) ** 2
        return mod
    def find_communities_louvain(self):
        """
        Finds flat communities using the Louvain algorithm (single-level optimization).
        This method treats the graph as undirected to optimize modularity.
        It updates self.nodes[...].community_id and self.communities.
        Returns the final modularity score.
        """
        
        # 1. Build an undirected representation
        adj_undirected = {nid: set() for nid in self.node_ids}
        edge_set = set((r['source_id'], r['target_id']) for _, r in self.edges_df.iterrows())
        
        m = 0 # Total number of undirected edges
        
        for (src, tgt) in edge_set:
            if src not in self.node_ids or tgt not in self.node_ids:
                continue
                
            adj_undirected[src].add(tgt)
            adj_undirected[tgt].add(src)
            
            # Count undirected edges
            if (tgt, src) in edge_set:
                if src < tgt: # Count (i,j) but not (j,i)
                    m += 1
            else:
                # If only (i,j) exists, it's one undirected edge
                m += 1 

        if m == 0:
            print("Graph has no edges, cannot run Louvain. Assigning all nodes to community 1.")
            self.communities = {1}
            for nid in self.node_ids:
                self.nodes[nid].community_id = 1
            return self.modularity()

        m2 = 2.0 * m # 2 * m

        # 2. Initialization
        communities = {nid: i for i, nid in enumerate(self.node_ids)} # Node -> Community ID
        node_degrees = {}   # Node -> Undirected degree
        community_degrees = {} # Community ID -> Sum of degrees of nodes in it

        for nid in self.node_ids:
            deg = len(adj_undirected[nid])
            node_degrees[nid] = deg
            comm_id = communities[nid]
            community_degrees[comm_id] = community_degrees.get(comm_id, 0) + deg

        # 3. Phase 1: Modularity Optimization
        moved = True
        while moved:
            moved = False
            
            # Iterate over nodes in a random order (helps algorithm)
            nodes_to_visit = list(self.node_ids)
            import random
            random.shuffle(nodes_to_visit)
            
            for node_id in nodes_to_visit:
                current_community = communities[node_id]
                k_i = node_degrees[node_id] # Degree of node i
                
                # Links from i to its own community
                k_i_in_current = 0
                for neighbor in adj_undirected[node_id]:
                    if communities[neighbor] == current_community:
                        k_i_in_current += 1
                
                best_community = current_community
                best_gain = 0.0
                
                # Check neighbor communities
                neighbor_communities = {} # map comm -> k_i_in_comm
                for neighbor in adj_undirected[node_id]:
                    comm = communities[neighbor]
                    neighbor_communities[comm] = neighbor_communities.get(comm, 0) + 1
                
                for target_community, k_i_in_target in neighbor_communities.items():
                    if target_community == current_community:
                        continue
                    
                    # Calculate gain of moving i from C_i to C_j
                    # dQ = (k_i_j - k_i_i) / (2*m) + ( (Sigma_tot_i - k_i - Sigma_tot_j) * k_i ) / ( (2*m)^2 )
                    
                    sigma_tot_i = community_degrees[current_community]
                    sigma_tot_j = community_degrees[target_community]
                    
                    term1 = (k_i_in_target - k_i_in_current) / m2
                    term2 = ( (sigma_tot_i - k_i) - sigma_tot_j ) * k_i / (m2 * m2)
                    
                    delta_q = term1 + term2
                    
                    if delta_q > best_gain:
                        best_gain = delta_q
                        best_community = target_community
                
                # If a move is found, make it
                if best_community != current_community:
                    moved = True
                    
                    # Update community data
                    community_degrees[current_community] -= k_i
                    community_degrees[best_community] += k_i
                    
                    # Move the node
                    communities[node_id] = best_community
        final_communities = {}
        next_comm_id = 1
        for comm_id in communities.values():
            if comm_id not in final_communities:
                final_communities[comm_id] = next_comm_id
                next_comm_id += 1
        
        self.communities = set(final_communities.values())
        for nid, comm_id in communities.items():
            self.nodes[nid].community_id = final_communities[comm_id]
            
        print(f"Louvain algorithm finished. Found {len(self.communities)} communities.")
        
        # Return the modularity of the new partition
        return [self.modularity(), self.permanence()]
    
    def _get_undirected_neighbors(self, node_id):
        """Helper to get all unique in and out neighbors (undirected neighborhood)."""
        if node_id not in self.node_id_to_idx:
            return set()
        neighbors = set(self.nodes[node_id].adj_list)
        idx_v = self.node_id_to_idx[node_id]
        neighbors.update(self.node_ids[i] for i in range(len(self.node_ids)) if self.adj_mat[i][idx_v] == 1)
        neighbors.discard(node_id)
        return neighbors

    def _get_existing_edges_set(self):
        """Helper to get a set of all (u,v) directed edges for quick lookup."""
        return {(r['source_id'], r['target_id']) for _, r in self.edges_df.iterrows() 
                if r['source_id'] in self.nodes and r['target_id'] in self.nodes}

    def _score_common_neighbors(self, u, v, neighbors_u, neighbors_v):
        """Calculates the Common Neighbors score."""
        return len(neighbors_u.intersection(neighbors_v))

    def _score_jaccard(self, u, v, neighbors_u, neighbors_v):
        """Calculates the Jaccard Coefficient."""
        intersection_size = len(neighbors_u.intersection(neighbors_v))
        union_size = len(neighbors_u.union(neighbors_v))
        if union_size == 0:
            return 0.0
        return intersection_size / union_size

    def _score_adamic_adar(self, u, v, neighbors_u, neighbors_v, all_neighbors_map):
        """Calculates the Adamic-Adar Index."""
        import math
        common = neighbors_u.intersection(neighbors_v)
        return sum(1 / math.log(len(all_neighbors_map.get(z, set()))) 
                  for z in common if len(all_neighbors_map.get(z, set())) > 1)

    def _score_preferential_attachment(self, u, v, neighbors_u, neighbors_v):
        """Calculates the Preferential Attachment score."""
        return len(neighbors_u) * len(neighbors_v)

    def predict_links(self, method='jaccard', top_k=10):
        """
        Predicts potential new links in the graph using a specified heuristic.
        
        This method treats the graph as UNDIRECTED for prediction,
        meaning it won't suggest (u,v) if (v,u) already exists.

        Args:
            method (str): The heuristic to use. 
                          Options: 'common_neighbors', 'jaccard', 
                          'adamic_adar', 'preferential_attachment'.
            top_k (int): The number of top-ranked potential links to return.

        Returns:
            list: A list of tuples (u, v, score), sorted by score descending.
        """
        score_functions = {
            'common_neighbors': self._score_common_neighbors,
            'jaccard': self._score_jaccard,
            'preferential_attachment': self._score_preferential_attachment,
        }
        
        if method not in score_functions and method != 'adamic_adar':
            valid_methods = list(score_functions.keys()) + ['adamic_adar']
            raise ValueError(f"Unknown method: {method}. Available methods are: {valid_methods}")
        
        existing_edges = self._get_existing_edges_set()
        all_neighbors = {nid: self._get_undirected_neighbors(nid) for nid in self.node_ids}
        
        potential_links = []
        
        for i in range(len(self.node_ids)):
            for j in range(i + 1, len(self.node_ids)):
                u, v = self.node_ids[i], self.node_ids[j]
                
                if (u, v) in existing_edges or (v, u) in existing_edges:
                    continue
                    
                neighbors_u, neighbors_v = all_neighbors[u], all_neighbors[v]
                
                score = (self._score_adamic_adar(u, v, neighbors_u, neighbors_v, all_neighbors) 
                        if method == 'adamic_adar' 
                        else score_functions[method](u, v, neighbors_u, neighbors_v))
                
                if score > 0:
                    potential_links.append((u, v, score))
        
        potential_links.sort(key=lambda x: x[2], reverse=True)
        return potential_links[:top_k]
    
    