# Retry with a simplified flowchart rendering
class Digraph:



flowchart = Digraph(format="png", graph_attr={"rankdir": "TB", "size": "6,8"})

# Simplified Nodes
flowchart.node("Start", "Démarrer", shape="ellipse")
flowchart.node("Service", "Publier le service\n(Serveur SOAP)", shape="box")
flowchart.node("UDDI", "Enregistrer dans l'annuaire\n(UDDIRegistry)", shape="box")
flowchart.node("ClientReq", "Client envoie une requête\nSOAP", shape="box")
flowchart.node("Process", "Traiter la requête\n(Service Implémentation)", shape="box")
flowchart.node("Response", "Retourner la réponse\nSOAP", shape="box")
flowchart.node("End", "Terminer", shape="ellipse")

# Simplified Edges
flowchart.edges([
    ("Start", "Service"),
    ("Service", "UDDI"),
    ("UDDI", "ClientReq"),
    ("ClientReq", "Process"),
    ("Process", "Response"),
    ("Response", "End")
])

# Render and display the flowchart
file_path = "/mnt/data/Simplified_Hotel_Service_Flowchart"
flowchart.render(file_path, view=False)

file_path + ".png"
