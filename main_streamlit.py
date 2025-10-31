import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from graph import Graph

st.set_page_config(page_title="Social Network Analysis", layout="wide")
st.title("📊 Social Network Analysis Dashboard")

@st.cache_data
def load_data(node_file, edge_file):
    try:
        g = Graph(node_file, edge_file)
        df = g.edges_df.copy()
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
            df['year'] = df['timestamp'].dt.year
        else:
            st.warning("Edge file has no 'timestamp' column.")
            df['year'] = None
        node_df = pd.read_csv(node_file)
        if 'join_timestamp' in node_df.columns:
            node_df['join_timestamp'] = pd.to_datetime(node_df['join_timestamp'], errors='coerce')
            node_df['join_year'] = node_df['join_timestamp'].dt.year
        else:
            st.warning("Node file has no 'join_timestamp' column.")
            node_df['join_year'] = None
        return g, df, node_df
    except Exception as e:
        st.error(f"Error loading graph: {e}")
        return None, None, None

@st.cache_data
def precalculate_metrics(_G, df, node_df):
    metrics = {}
    with st.spinner("🔄 Precalculating metrics..."):
        metrics['density'] = _G.density()
        metrics['global_clustering'] = _G.global_clustering()
        metrics['transitivity'] = _G.transitivity()
        metrics['degree_distribution'] = _G.degree_distribution()
        metrics['degree_centrality'] = _G.degree_centrality()
        metrics['pagerank'] = _G.pagerank()
        metrics['betweenness_centrality'] = _G.betweenness_centrality()
        metrics['eigenvector_centrality'] = _G.eigenvector_centrality()
        metrics['connected_components'] = _G.connected_components()
        
        prod = defaultdict(int)
        for u, v in _G.filter_edges_by_type("wrote") + _G.filter_edges_by_type("liked") + _G.filter_edges_by_type("member_of"):
            prod[u] += 1
        metrics['productivity'] = dict(prod)
        
        metrics['reciprocity'] = _G.reciprocity(edge_types=['friend_of', 'liked', 'tagged_in'])
        metrics['location_assortativity'] = _G.assortativity('location')
        metrics['degree_assortativity'] = _G.assortativity('degree')
        
        if 'edge_type' in df.columns:
            df_users = df[df['edge_type'].isin(['liked', 'tagged_in', 'member_of'])]
            metrics['frequent_pairs'] = df_users.groupby(['source_id', 'target_id']).size().sort_values(ascending=False).head(10) if not df_users.empty else pd.Series()
        else:
            metrics['frequent_pairs'] = pd.Series()
        
        metrics['evolution'] = df.groupby(['year', 'edge_type']).size().unstack(fill_value=0) if 'year' in df.columns and df['year'].notna().any() else pd.DataFrame()
        
        if 'node_type' in node_df.columns and 'topic' in node_df.columns:
            group_topics = node_df[node_df['node_type'].str.lower() == 'group']['topic'].dropna()
            group_topics = group_topics[group_topics.str.upper() != '_NA_']
            metrics['topic_counts'] = group_topics.value_counts().head(10)
        else:
            metrics['topic_counts'] = pd.Series()
        
        if 'join_year' in node_df.columns and 'topic' in node_df.columns:
            group_df = node_df[node_df['node_type'].str.lower() == 'group']
            metrics['topic_evolution'] = group_df.groupby(['join_year', 'topic']).size().unstack(fill_value=0) if not group_df.empty else pd.DataFrame()
        else:
            metrics['topic_evolution'] = pd.DataFrame()
        
        metrics['node_growth'] = node_df.groupby(['join_year', 'node_type']).size().unstack(fill_value=0) if 'join_year' in node_df.columns else pd.DataFrame()
    
    st.success("✅ Metrics ready!")
    return metrics

def plot_centrality(centrality_dict, title):
    if not centrality_dict:
        st.warning("Could not calculate centrality.")
        return
    top_10 = sorted(centrality_dict.items(), key=lambda x: x[1], reverse=True)[:10]
    df = pd.DataFrame(top_10, columns=["Node ID", "Score"]).set_index("Node ID")
    st.dataframe(df)
    st.bar_chart(df)

st.sidebar.title("📁 Data Input")
st.sidebar.info("Using: nodes.csv and edges.csv")

G, df, node_df = load_data("./dataset/nodes.csv", "./dataset/edges.csv")
if G is None:
    st.stop()

metrics = precalculate_metrics(G, df, node_df)

if 'louvain_run' not in st.session_state:
    st.session_state.louvain_run = False
    st.session_state.modularity = 0.0
    st.session_state.permanence = 0.0

questions = [
    "1. Network Overview: How large and dense is the network?",
    "2. Network Shape: What does the degree distribution look like?",
    "3. User Productivity: What is the distribution of user activity?",
    "4. Connectivity: Is the network fragmented or well-connected?",
    "5. Network Reach: What is the (estimated) diameter?",
    "6. Local Cohesion: Do users form tight-knit clusters?",
    "7. Key Players: Who are the most central users?",
    "8. Flat Communities: What are the main (Louvain) communities?",
    "9. Community Quality: How strong are these communities?",
    "10. Community Size: What is the distribution of community sizes?",
    "11. Overlapping Communities: Which users bridge multiple groups?",
    "12. Reciprocity: What fraction of relationships are mutual?",
    "13. Assortativity: Do 'birds of a feather' flock together?",
    "14. Frequent Interactions: Which user pairs interact the most?",
    "15. Content Analysis: What are the dominant topics and groups?",
    "16. Growth: How has the network grown over time?",
    "17. Topic Evolution: How do group topics change over time?",
    "18. Link Prediction: Which new connections are most likely?",
    "19. Resilience: How resilient is the network to hub removal?",
    "20. Anomaly Detection: Which nodes are structural outliers?",
]

selected = st.selectbox("Select a question:", questions)
st.markdown("---")

# Q1: Network Overview
if selected == questions[0]:
    st.subheader(questions[0])
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Nodes", len(G.node_ids))
    col2.metric("Total Edges", len(G.edges_df))
    col3.metric("Graph Density", f"{metrics['density']:.5f}")
    col4.metric("Avg. Global Clustering", f"{metrics['global_clustering']:.3f}")
    st.subheader("Edge Type Breakdown")
    if 'edge_type' in G.edges_df.columns:
        edge_counts = G.edges_df['edge_type'].value_counts()
        st.dataframe(edge_counts)
        st.bar_chart(edge_counts)
    else:
        st.info("No 'edge_type' column found.")

# Q2: Degree Distribution
elif selected == questions[1]:
    st.subheader(questions[1])
    st.write("Shows how many nodes have a certain number of connections.")
    dist = metrics['degree_distribution']
    if not dist:
        st.warning("No degree distribution to plot.")
    else:
        degrees, counts = sorted(dist.keys()), [dist[d] for d in sorted(dist.keys())]
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.bar(degrees, counts, color='skyblue', width=0.8)
        ax.set_title("Node Degree Distribution", size=16)
        ax.set_xlabel("Degree", size=12)
        ax.set_ylabel("Count", size=12)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        st.pyplot(fig)

# Q3: User Productivity
elif selected == questions[2]:
    st.subheader(questions[2])
    st.write("User activity based on posts, likes, and group memberships.")
    prod = metrics['productivity']
    if not prod:
        st.warning("No activity edges found.")
    else:
        prod_sorted = sorted(prod.items(), key=lambda x: x[1], reverse=True)[:20]
        prod_df = pd.DataFrame(prod_sorted, columns=["User ID", "Score"]).set_index("User ID")
        st.dataframe(prod_df)
        st.bar_chart(prod_df)

# Q4: Connectivity
elif selected == questions[3]:
    st.subheader(questions[3])
    st.write("Shows if the network is fragmented or well-connected.")
    comps = metrics['connected_components']
    if not comps:
        st.warning("No components found.")
    else:
        col1, col2 = st.columns(2)
        col1.metric("Number of Components", len(comps))
        col2.metric("Largest Component Size", f"{len(max(comps, key=len))} nodes")
        comp_sizes = sorted([len(c) for c in comps], reverse=True)[:20]
        st.bar_chart(pd.DataFrame(comp_sizes, columns=["Size"]))

# Q5: Diameter
elif selected == questions[4]:
    st.subheader(questions[4])
    st.warning("⚠️ Slow calculation - estimated by sampling if graph is large.")
    if st.button("Calculate Diameter"):
        with st.spinner("Calculating..."):
            diameter = G.diameter()
        st.metric("Estimated Diameter", diameter)

# Q6: Local Cohesion
elif selected == questions[5]:
    st.subheader(questions[5])
    st.write("Do users form tight-knit circles?")
    col1, col2 = st.columns(2)
    col1.metric("Global Clustering", f"{metrics['global_clustering']:.3f}")
    col2.metric("Transitivity", f"{metrics['transitivity']:.3f}")

# Q7: Key Players
elif selected == questions[6]:
    st.subheader(questions[6])
    metric = st.selectbox("Select Centrality:", 
                          ("Degree (Popularity)", "PageRank (Influence)", "Betweenness (Broker)", "Eigenvector (Connected to Influencers)"))
    if metric == "Degree (Popularity)":
        plot_centrality(metrics['degree_centrality'], "Degree")
    elif metric == "PageRank (Influence)":
        plot_centrality(metrics['pagerank'], "PageRank")
    elif metric == "Betweenness (Broker)":
        plot_centrality(metrics['betweenness_centrality'], "Betweenness")
    else:
        plot_centrality(metrics['eigenvector_centrality'], "Eigenvector")
    
# Q8: Louvain Communities
elif selected == questions[7]:
    st.subheader(questions[7])
    st.write("Partition network into distinct communities.")
    if st.button("Run Louvain"):
        with st.spinner("Finding communities..."):
            mod, perm = G.find_communities_louvain()
            st.session_state.louvain_run = True
            st.session_state.modularity = mod
            st.session_state.permanence = perm
            st.success(f"Found {len(G.communities)} communities!")
    if st.session_state.louvain_run:
        st.info(f"{len(G.communities)} communities found.")

# Q9: Community Quality
elif selected == questions[8]:
    st.subheader(questions[8])
    if not st.session_state.louvain_run:
        st.warning("Run Louvain (Q8) first.")
    else:
        col1, col2 = st.columns(2)
        col1.metric("Modularity", f"{st.session_state.modularity:.4f}")
        col2.metric("Avg. Permanence", f"{st.session_state.permanence:.4f}")

# Q10: Community Size Distribution
elif selected == questions[9]:
    st.subheader(questions[9])
    if not st.session_state.louvain_run:
        st.warning("Run Louvain (Q8) first.")
    else:
        community_ids = [G.nodes[nid].community_id for nid in G.node_ids]
        counts = Counter(community_ids)
        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        comm_labels = [str(c[0]) for c in sorted_counts]
        sizes = [c[1] for c in sorted_counts]
        fig, ax = plt.subplots(figsize=(12, 7))
        colors = plt.cm.get_cmap('tab20', len(comm_labels))
        ax.bar(comm_labels, sizes, color=[colors(i) for i in range(len(comm_labels))])
        ax.set_title("Community Sizes", size=16)
        ax.set_xlabel("Community ID", size=12)
        ax.set_ylabel("Nodes", size=12)
        if len(comm_labels) > 20:
            ax.tick_params(axis='x', rotation=90, labelsize=8)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        st.pyplot(fig)
        plt.close(fig)

# Q11: Overlapping Communities
elif selected == questions[10]:
    st.subheader(questions[10])
    st.write("LFM algorithm allows nodes to belong to multiple communities.")
    if st.button("Run LFM"):
        with st.spinner("Finding overlapping communities..."):
            comm_list, node_map = G.detect_overlapping_communities()
            st.session_state.overlapping_comms = node_map
            st.success(f"Found {len(comm_list)} overlapping communities.")
    if 'overlapping_comms' in st.session_state:
        node_map = st.session_state.overlapping_comms
        overlap_nodes = {nid: comms for nid, comms in node_map.items() if len(comms) > 1}
        st.metric("Nodes in >1 Community", len(overlap_nodes))
        overlap_df = pd.DataFrame([
            (nid, len(comms), ", ".join(list(comms)[:3])) for nid, comms in overlap_nodes.items()
        ], columns=["Node ID", "Count", "Communities"])
        st.dataframe(overlap_df.sort_values(by="Count", ascending=False).head(20))

# Q12: Reciprocity
elif selected == questions[11]:
    st.subheader(questions[11])
    st.metric("Reciprocity", f"{metrics['reciprocity']:.3f}")

# Q13: Assortativity
elif selected == questions[12]:
    st.subheader(questions[12])
    col1, col2 = st.columns(2)
    col1.metric("Location Assortativity", f"{metrics['location_assortativity']:.3f}")
    col2.metric("Degree Assortativity", f"{metrics['degree_assortativity']:.3f}")

# Q14: Frequent Interactions
elif selected == questions[13]:
    st.subheader(questions[13])
    if metrics['frequent_pairs'].empty:
        st.warning("No interaction edges found.")
    else:
        st.dataframe(metrics['frequent_pairs'].rename('Interactions').reset_index())

# Q15: Content Analysis
elif selected == questions[14]:
    st.subheader(questions[14])
    if metrics['topic_counts'].empty:
        st.info("No valid topic data.")
    else:
        st.dataframe(metrics['topic_counts'])
        st.bar_chart(metrics['topic_counts'])

# Q16: Network Growth
elif selected == questions[15]:
    st.subheader(questions[15])
    if not metrics['node_growth'].empty:
        st.subheader("Node Growth")
        st.line_chart(metrics['node_growth'])
    if not metrics['evolution'].empty:
        st.subheader("Edge Growth")
        st.line_chart(metrics['evolution'])
    if metrics['node_growth'].empty and metrics['evolution'].empty:
        st.warning("No temporal data available.")

# Q17: Topic Evolution
elif selected == questions[16]:
    st.subheader(questions[16])
    if metrics['topic_evolution'].empty:
        st.warning("Requires temporal and topic data.")
    else:
        top_topics = metrics['topic_evolution'].sum().sort_values(ascending=False).head(10).index
        st.line_chart(metrics['topic_evolution'][top_topics])

# Q18: Link Prediction
elif selected == questions[17]:
    st.subheader(questions[17])
    pred_method = st.selectbox("Select Method:", 
                            ("jaccard", "adamic_adar", "preferential_attachment", "common_neighbors"))
    if st.button("Run Prediction (Top 10)"):
        with st.spinner("Calculating..."):
            predictions = G.predict_links(method=pred_method, top_k=10)
            st.dataframe(pd.DataFrame(predictions, columns=["Node 1", "Node 2", "Score"]))

# Q19: Resilience
elif selected == questions[18]:
    st.subheader(questions[18])
    hubs_to_remove = st.slider("Hubs to remove:", 1, 20, 3)
    if st.button("Run Test"):
        with st.spinner(f"Removing top {hubs_to_remove} hubs..."):
            degs = G.degree()
            removed_nodes = [u for u, _ in sorted(degs.items(), key=lambda x: x[1], reverse=True)[:hubs_to_remove]]
            comps_before = G.connected_components()
            remaining_nodes = [n for n in G.node_ids if n not in removed_nodes]
            adj_list_after = {n: [neighbor for neighbor in G.nodes[n].adj_list if neighbor not in removed_nodes] 
                        for n in remaining_nodes}
            comps_after = []
            visited = set()
            for node in remaining_nodes:
                if node not in visited:
                    comp = set()
                    stack = [node]
                    while stack:
                        cur = stack.pop()
                        if cur not in comp:
                            comp.add(cur)
                            visited.add(cur)
                            neighbors = set(adj_list_after[cur])
                            for src in remaining_nodes:
                                if cur in adj_list_after[src]:
                                    neighbors.add(src)
                            stack.extend(neighbors - comp)
                    comps_after.append(comp)
        st.write(f"Removed: {', '.join(removed_nodes)}")
        col1, col2 = st.columns(2)
        col1.metric("Components Before", len(comps_before))
        col2.metric("Components After", len(comps_after))
        if comps_after and comps_before:
            col1.metric("Largest (Before)", len(max(comps_before, key=len)))
            col2.metric("Largest (After)", len(max(comps_after, key=len)))

# Q20: Anomaly Detection
elif selected == questions[19]:
    st.subheader(questions[19])
    anomaly_type = st.selectbox("Select Type:", 
                                ("Global Degree Outliers", "Local Degree Outliers", 
                                "Bridge Nodes (Low Clustering)", "Splinter Communities"))
    with st.spinner(f"Detecting {anomaly_type}..."):
        if anomaly_type == "Global Degree Outliers":
            outliers = G.detect_degree_outliers(threshold_z=3.0)
            st.dataframe(pd.DataFrame(outliers, columns=["Node ID", "Degree", "Z-Score"]))
        elif anomaly_type == "Local Degree Outliers":
            outliers = G.detect_local_degree_outliers(threshold_z=2.0)
            st.dataframe(pd.DataFrame(outliers, columns=["Node ID", "Degree", "Avg Neighbor Degree", "Z-Score"]))
        elif anomaly_type == "Bridge Nodes (Low Clustering)":
            outliers = G.detect_low_clustering_nodes(max_clustering_coeff=0.0)
            st.dataframe(pd.DataFrame(outliers, columns=["Node ID", "Degree", "Clustering"]).sort_values(by="Degree", ascending=False))
        else:
            if not st.session_state.louvain_run:
                st.warning("Run Louvain (Q8) first.")
            else:
                outliers = G.detect_community_outliers(min_community_size=5)
                st.json(outliers) if outliers else st.success("No splinter communities.")
