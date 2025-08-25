import pandas as pd
from pyvis.network import Network
import webbrowser
import os

# --- 1. Load the Datasets ---
# Ensure 'nodes.csv' and 'edges.csv' are in the same directory as this script.
try:
    nodes_df = pd.read_csv('nodes.csv')
    edges_df = pd.read_csv('edges.csv')
except FileNotFoundError:
    print("Error: 'nodes.csv' and 'edges.csv' not found.")
    print("Please make sure these files are in the correct directory and try again.")
    exit()

# --- 2. Initialize the Pyvis Network ---
# Create a Network object. `height` and `width` define the canvas size.
# `notebook=False` is used when running as a standalone script.
# `cdn_resources='in_line'` bundles all necessary JS/CSS into the HTML file.
net = Network(height="800px", width="100%", bgcolor="#222222", font_color="white", notebook=False, cdn_resources='in_line')

# --- 3. Define Node Styles ---
# We can set different colors, shapes, and sizes for each node type.
node_styles = {
    'User': {'color': '#007bff', 'shape': 'dot', 'size': 20},
    'Post': {'color': '#28a745', 'shape': 'square', 'size': 15},
    'Group': {'color': '#dc3545', 'shape': 'triangle', 'size': 25}
}

# --- 4. Add Nodes to the Graph ---
# We iterate through the nodes dataframe and add each one to the network.
for _, row in nodes_df.iterrows():
    node_id = row['node_id']
    node_type = row['node_type']
    style = node_styles.get(node_type, {}) # Get the style for this node type

    # Create a descriptive label and a hover title
    if node_type == 'User':
        label = row['username']
        title = f"User: {row['username']}<br>Location: {row['location']}<br>Joined: {row['join_timestamp']}"
    elif node_type == 'Group':
        label = row['group_name']
        title = f"Group: {row['group_name']}<br>Topic: {row['topic']}"
    elif node_type == 'Post':
        label = f"Post ({node_id})" # Keep post labels short
        content = row['content']
        # Truncate content for the title if it's too long
        title = f"Post: {(content[:75] + '...') if len(content) > 75 else content}"
    else:
        label = node_id
        title = node_id

    net.add_node(
        node_id,
        label=label,
        title=title,
        color=style.get('color'),
        shape=style.get('shape'),
        size=style.get('size')
    )

# --- 5. Add Edges to the Graph ---
# We iterate through the edges dataframe to connect the nodes.
for _, row in edges_df.iterrows():
    net.add_edge(
        row['source_id'],
        row['target_id'],
        title=f"Type: {row['edge_type']}<br>Timestamp: {row['timestamp']}" # Edge info on hover
    )

# --- 6. Generate the Interactive HTML file ---
# Add physics options for a better user experience
net.set_options("""
var options = {
  "physics": {
    "barnesHut": {
      "gravitationalConstant": -30000,
      "centralGravity": 0.1,
      "springLength": 150
    },
    "minVelocity": 0.75
  }
}
""")

output_filename = "interactive_social_graph.html"
try:
    net.show(output_filename, notebook=False)
    print(f"✅ Graph visualization successfully saved as '{output_filename}'")
    
    # Automatically open the file in the default web browser
    webbrowser.open('file://' + os.path.realpath(output_filename))
    
except Exception as e:
    print(f"An error occurred while generating the HTML file: {e}")