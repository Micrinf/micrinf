//! Reading order from the two order heads of the layout model (D2RO: a relative "i before j" matrix and a
//! "j directly follows i" successor matrix, both over the 300 queries).
//!
//! Follows `compute_reading_order` / `_get_order_single_image` / `_remove_cycles` / `_topological_sort` of PaddleX
//! (`paddlex/inference/models/layout_analysis/utils.py`, Apache-2.0), the same algorithm as
//! `PPDocLayoutV4ImageProcessor._decode_reading_order` of transformers:
//! 1. edges `i -> j` where the successor logit is above 0;
//! 2. while the graph has a cycle (the first one a depth-first search finds), drop its weakest edge;
//! 3. split into connected components (undirected view);
//! 4. inside a component: Kahn's topological sort; among the free nodes the one with the highest Borda count of the
//!    relative scores wins (ties: smaller index);
//! 5. components go by the mean "vote" (column sum of the relative scores) of their nodes, smallest first.

/// 0-based reading rank of each of `n` boxes. `successor` and `relative` are `n x n`, row-major.
pub fn decode_order(n: usize, successor: &[f32], relative: &[f32]) -> Vec<usize> {
    assert_eq!(successor.len(), n * n);
    assert_eq!(relative.len(), n * n);
    if n <= 1 {
        return vec![0; n];
    }
    // edges in row-major order (the order of numpy's nonzero)
    let mut edges: Vec<((usize, usize), f64)> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i != j && successor[i * n + j] > 0.0 {
                edges.push(((i, j), successor[i * n + j] as f64));
            }
        }
    }
    let dag = remove_cycles(n, edges);
    let components = components(n, &dag);

    // sigmoid of the relative logits (stable form), diagonal 0
    let mut score = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            if i != j {
                let x = relative[i * n + j] as f64;
                let e = (-x.abs()).exp();
                score[i * n + j] = if x >= 0.0 { 1.0 / (1.0 + e) } else { e / (1.0 + e) };
            }
        }
    }
    let votes: Vec<f64> = (0..n).map(|j| (0..n).map(|i| score[i * n + j]).sum()).collect();

    let mut sequences: Vec<(f64, Vec<usize>)> = Vec::new();
    for comp in &components {
        let mean = comp.iter().map(|&v| votes[v]).sum::<f64>() / comp.len() as f64;
        let seq = if comp.len() == 1 {
            comp.clone()
        } else {
            let mut sorted = comp.clone();
            sorted.sort_unstable();
            let local = |v: usize| sorted.iter().position(|&x| x == v);
            let edges: Vec<(usize, usize)> = dag.iter().filter_map(|&(u, v)| Some((local(u)?, local(v)?))).collect();
            let m = sorted.len();
            let mut rel = vec![0f64; m * m];
            for a in 0..m {
                for b in 0..m {
                    rel[a * m + b] = score[sorted[a] * n + sorted[b]];
                }
            }
            topological_sort(m, &edges, &rel).into_iter().map(|k| sorted[k]).collect()
        };
        sequences.push((mean, seq));
    }
    // stable, like Python's sort
    sequences.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank = vec![0usize; n];
    for (r, node) in sequences.iter().flat_map(|(_, s)| s.iter()).enumerate() {
        rank[*node] = r;
    }
    rank
}

fn dfs(
    v: usize,
    graph: &[Vec<usize>],
    visited: &mut [bool],
    on_stack: &mut [bool],
    path: &mut Vec<usize>,
) -> Option<Vec<usize>> {
    visited[v] = true;
    on_stack[v] = true;
    path.push(v);
    for &w in &graph[v] {
        if !visited[w] {
            if let Some(c) = dfs(w, graph, visited, on_stack, path) {
                return Some(c);
            }
        } else if on_stack[w] {
            let start = path.iter().position(|&x| x == w).expect("on the path");
            return Some(path[start..].to_vec());
        }
    }
    path.pop();
    on_stack[v] = false;
    None
}

fn find_cycle(n: usize, edges: &[((usize, usize), f64)]) -> Option<Vec<usize>> {
    let mut graph = vec![Vec::new(); n];
    for ((i, j), _) in edges {
        graph[*i].push(*j);
    }
    let (mut visited, mut on_stack) = (vec![false; n], vec![false; n]);
    for v in 0..n {
        if !visited[v] {
            if let Some(c) = dfs(v, &graph, &mut visited, &mut on_stack, &mut Vec::new()) {
                return Some(c);
            }
        }
    }
    None
}

fn remove_cycles(n: usize, mut edges: Vec<((usize, usize), f64)>) -> Vec<(usize, usize)> {
    while let Some(cycle) = find_cycle(n, &edges) {
        let mut weakest: Option<(usize, usize)> = None;
        let mut weakest_conf = 1e8;
        for k in 0..cycle.len() {
            let e = (cycle[k], cycle[(k + 1) % cycle.len()]);
            if let Some((_, c)) = edges.iter().find(|(key, _)| *key == e) {
                if *c < weakest_conf {
                    weakest = Some(e);
                    weakest_conf = *c;
                }
            }
        }
        match weakest {
            Some(e) => edges.retain(|(key, _)| *key != e),
            None => break,
        }
    }
    edges.into_iter().map(|(k, _)| k).collect()
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Connected components (undirected), ordered by their first node.
fn components(n: usize, edges: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut parent: Vec<usize> = (0..n).collect();
    for &(a, b) in edges {
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            parent[ra] = rb;
        }
    }
    let mut roots: Vec<usize> = Vec::new();
    let mut out: Vec<Vec<usize>> = Vec::new();
    for v in 0..n {
        let r = find(&mut parent, v);
        match roots.iter().position(|&x| x == r) {
            Some(k) => out[k].push(v),
            None => {
                roots.push(r);
                out.push(vec![v]);
            }
        }
    }
    out
}

fn topological_sort(n: usize, edges: &[(usize, usize)], rel: &[f64]) -> Vec<usize> {
    let mut indeg = vec![0usize; n];
    let mut graph = vec![Vec::new(); n];
    for &(i, j) in edges {
        graph[i].push(j);
        indeg[j] += 1;
    }
    let mut candidates: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut result = Vec::with_capacity(n);
    while !candidates.is_empty() {
        let best = if candidates.len() == 1 {
            candidates[0]
        } else {
            let (mut best, mut best_score) = (usize::MAX, -1.0f64);
            for &c in &candidates {
                let s: f64 = candidates.iter().filter(|&&o| o != c).map(|&o| rel[c * n + o]).sum();
                if s > best_score || (s == best_score && c < best) {
                    best_score = s;
                    best = c;
                }
            }
            best
        };
        candidates.retain(|&c| c != best);
        result.push(best);
        for &w in &graph[best] {
            indeg[w] -= 1;
            if indeg[w] == 0 {
                candidates.push(w);
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_in_reverse_index_order() {
        // 2 -> 0 -> 1 by successor logits; the relative matrix agrees
        let mut succ = vec![-1e4f32; 9];
        succ[2 * 3] = 5.0;
        succ[1] = 5.0;
        let mut rel = vec![-5f32; 9];
        for &(i, j) in &[(2, 0), (2, 1), (0, 1)] {
            rel[i * 3 + j] = 5.0;
        }
        assert_eq!(decode_order(3, &succ, &rel), vec![1, 2, 0]);
    }

    #[test]
    fn cycle_loses_its_weakest_edge() {
        // 0 -> 1 (9), 1 -> 2 (8), 2 -> 0 (1): the last one goes
        let mut succ = vec![-1e4f32; 9];
        succ[1] = 9.0;
        succ[3 + 2] = 8.0;
        succ[2 * 3] = 1.0;
        let rel = vec![0f32; 9];
        assert_eq!(decode_order(3, &succ, &rel), vec![0, 1, 2]);
    }

    #[test]
    fn components_by_votes() {
        // two unconnected boxes; the relative logits say 1 comes before 0
        let succ = vec![-1e4f32; 4];
        let rel = vec![0.0, -4.0, 4.0, 0.0];
        assert_eq!(decode_order(2, &succ, &rel), vec![1, 0]);
    }
}
