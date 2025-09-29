import math
import heapq
from collections import defaultdict, namedtuple

Station = namedtuple("Station", ["name", "x", "y"])
Edge = namedtuple("Edge", ["frm", "to", "cost", "line"])

STATIONS = {
    "A": Station("A", 0.0, 0.0),
    "B": Station("B", 1.5, 0.2),
    "C": Station("C", 3.0, 0.0),
    "D": Station("D", 4.2, 0.8),
    "E": Station("E", 5.5, 0.0),
    "F": Station("F", 2.5, -1.5),
    "G": Station("G", 4.0, -1.5),
    "H": Station("H", 6.0, -1.0),
    "I": Station("I", 7.5, 0.5),
    "J": Station("J", 7.0, 2.0),
    "K": Station("K", 5.0, 2.5),
    "L": Station("L", 2.0, 2.0),
}

KB_EDGES = [
    Edge("A","B",3,"L1"),
    Edge("B","C",3,"L1"),
    Edge("C","D",4,"L1"),
    Edge("D","E",3,"L1"),
    Edge("F","G",3,"L2"),
    Edge("G","H",3,"L2"),
    Edge("H","I",4,"L2"),
    Edge("L","K",3,"L3"),
    Edge("K","J",3,"L3"),
    Edge("K","I",4,"L3"),
    Edge("B","L",4,"walk"),
    Edge("C","F",5,"walk"),
    Edge("D","G",3,"walk"),
    Edge("E","H",6,"walk"),
    Edge("J","I",2,"walk"),
    Edge("C","G",6,"L1"),
]

def build_graph_from_kb(edges, bidirectional=True):
    graph = defaultdict(list)
    for e in edges:
        graph[e.frm].append((e.to, e.cost, e.line))
        if bidirectional:
            graph[e.to].append((e.frm, e.cost, e.line))
    return graph


def euclid_heuristic(a_name, b_name, stations):
    a = stations[a_name]
    b = stations[b_name]
    return math.hypot(a.x - b.x, a.y - b.y)

def a_star(graph, stations, start, goal, heuristic_fn, transfer_penalty=2, debug=False):
    open_heap = []
    heapq.heappush(open_heap, (heuristic_fn(start, goal, stations), 0, start, None, [start], []))
    closed = dict()
    expansions = []
    while open_heap:
        f, g, current, cur_line, path, lines_seq = heapq.heappop(open_heap)
        if debug:
            expansions.append((current, g, heuristic_fn(current, goal, stations), f, cur_line, path.copy(), lines_seq.copy()))
        if current == goal:
            return {"path": path, "cost": g, "lines": lines_seq, "expansions": expansions}
        if current in closed and g >= closed[current]:
            continue
        closed[current] = g
        for neighbor, cost, line in graph.get(current, []):
            g2 = g + cost
            transfer = 0
            if cur_line is not None and line != cur_line and line != "walk" and cur_line != "walk":
                transfer = transfer_penalty
            g2 += transfer
            f2 = g2 + heuristic_fn(neighbor, goal, stations)
            path2 = path + [neighbor]
            lines_seq2 = lines_seq + [line]
            heapq.heappush(open_heap, (f2, g2, neighbor, line, path2, lines_seq2))
    return None

def format_route(result):
    if not result:
        return "No se encontró ruta."
    s = []
    s.append("Ruta: " + " -> ".join(result['path']))
    s.append("Costo total (minutos): " + str(result['cost']))
    s.append("Líneas/movimientos: " + " | ".join(result['lines']))
    return "\n".join(s)

def main():
    print("Construyendo grafo desde KB extendida...")
    graph = build_graph_from_kb(KB_EDGES, bidirectional=True)
    tests = [("A","I"),("F","K"),("B","J"),("L","E")]
    for s,g in tests:
        print("\n--- Prueba: {} -> {} ---".format(s,g))
        res = a_star(graph, STATIONS, s, g, euclid_heuristic, transfer_penalty=2, debug=True)
        print(format_route(res))
        print("Nodos expandidos (orden de extracción de la cola, con g,h,f):")
        for i,exp in enumerate(res['expansions'][:12]):
            node, gval, hval, fval, cline, path, lseq = exp
            print(" {0:2d}. Nodo={1:2s}  g={2:.2f}  h={3:.2f}  f={4:.2f}  linea_actual={5}  camino={6}".format(i+1,node,gval,hval,fval,cline,path))

if __name__ == '__main__':
    main()
