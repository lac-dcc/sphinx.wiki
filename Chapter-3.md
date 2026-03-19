# Applications: Liveness Analysis

In the previous chapters ([Chapter 1: Understanding ProGraML](Chapter-1) and [Chapter 2: From MLIR to ProGraML](Chapter-2)), we introduced how programs can be represented as graphs and discussed how the **MLIR** [2] framework provides a flexible multi-level infrastructure for modern compilers. We now build on these ideas by connecting MLIR with **ProGraML** [1] in a practical setting. As a concrete example, we apply this approach to one of the core analyses used in compiler optimization: **[Liveness Analysis](https://en.wikipedia.org/wiki/Live-variable_analysis)** [3]. Rather than relying solely on traditional data-flow formulations, we explore how this analysis can be modeled using graph-based representations.

## 1. What is Liveness Analysis?

At its core, a compiler needs to understand the lifespan of every variable in a program. A variable is considered live at a program point if its current value may be used along some path in the future before being redefined. Otherwise, the variable is considered dead at that point.

Why does this matter? Knowing exactly when variables live and die is crucial for several classic compiler optimizations:

* [Register Allocation](https://en.wikipedia.org/wiki/Register_allocation): Since CPUs provide a limited number of fast registers, variables that are not simultaneously live can safely share the same physical register.

* [Dead Code Elimination](https://en.wikipedia.org/wiki/Dead-code_elimination): If an instruction computes a value for a variable that is already dead, then it has no effect on the program’s observable behavior and can be safely removed.

* [Uninitialized Variable Detection](https://en.wikipedia.org/wiki/Uninitialized_variable): If liveness analysis determines that a variable is "live" (meaning it is about to be read) at the very beginning of a function or before any definition of it has occurred, the compiler can flag this as a logical error and issue a "variable used uninitialized" warning to the developer.

Traditionally, compilers solve this problem using [data-flow equations](https://homepages.dcc.ufmg.br/~fernando/classes/dcc888/ementa/slides/IntroDataFlow.pdf), performing a backward analysis over the Control Flow Graph ([CFG](https://en.wikipedia.org/wiki/Control-flow_graph)) until the live-in and live-out sets converge for each instruction. In this work, we revisit this problem from a graph-based learning perspective, leveraging ProGraML representations instead of explicitly defined data-flow equations.

### A Simple Example: Tracing Liveness

To truly understand liveness, we need to flip how we usually read code. Since a variable’s usefulness is determined entirely by its future reads, liveness is a classic example of a [backward data-flow analysis](https://en.wikipedia.org/wiki/Data-flow_analysis#Backward_analysis). As a result, compilers analyze control flow backward, from the end of the program to the beginning.

Furthermore, compilers don’t just consider the instructions themselves; they also examine the spaces between them, known as program points. Let’s look at a basic block of C code and map out exactly where each variable becomes live and where it dies (see Figure 1).

<p align="center">
  <img src="images/Chapter3_LivenessExample.png" alt="ProGraML Graph" width="95%">
  <br>
  <em>Figure 1: A visual trace of live variables. The dashed lines (p1–p6) represent the program points between instructions. A variable's lifespan begins at its definition (hollow circle) and ends immediately after its final use (filled circle with an outline).</em>
</p>

If we track what is "live" by moving backward from the bottom to the top of our diagram, the compiler's logic becomes clear:

* **At point `p6` (Program Exit)**: Execution is complete. No future instructions exist, so no variables are live.
* **At point `p5`**: Moving one step up, the compiler sees the upcoming instruction (`return z + w`). To execute this, it must have the values of `z` and `w` ready. Therefore, both are marked as live.
* **At point `p4`**: Looking forward, the instruction `int w = x * y + z` requires `x`, `y`, and `z`. Consequently, all three of these variables are simultaneously live at `p4`.
* **At point `p3`**: Here, the compiler looks forward to `int z = x + y`, which requires `x` and `y`. Therefore, only `x` and `y` are live at p3.
* **At point `p2`**: Only `x` has been defined, and is still needed for future instructions, making it the only live variable here.
* **At point `p1` (Program Start)**: We reach the very beginning of the block. No variables have been defined yet, so nothing is live.

### The Optimization Payoff

Liveness provides the compiler with the necessary information to implement transformations such as register allocation. For instance, if we draw a horizontal line right across program point `p4`, it
intersects three distinct live ranges: `x`, `y`, and `z`. Because all three variables are needed at the exact same time, they cannot share storage. This constraint forces the compiler to allocate a minimum of three distinct hardware registers to execute that section.

---

## 2. Solving Liveness Analysis Using ProGraML and GNNs

When we translate our code into a ProGraML graph, the way we approach liveness analysis shifts from analyzing text-like IR to navigating an interconnected network. ProGraML represents instructions, variables, and constants as distinct nodes, connected by typed edges, specifically Control Flow, Data Flow, and Call edges.

### Formulating the Machine Learning Task

To train a machine learning model to understand liveness, we first need to generate perfect "ground truth" labels. ProGraML achieves this by running classic iterative data-flow equations directly over the graph's nodes and edges. It traverses the reverse control-flow edges backward from the program's exit nodes, calculating the exact Live-In and Live-Out sets for every node based on where data-flow edges are generated and consumed.

Once the ground truth is computed, how do we actually teach a Graph Neural Network ([GNN](https://en.wikipedia.org/wiki/Graph_neural_network)) to predict liveness natively? The authors of ProGraML frame this as a [Binary Node Classification](https://en.wikipedia.org/wiki/Binary_classification) task.

If we want to know the live range of a specific variable, the graph is annotated as follows:

* The Root Node: The specific instruction that defines the variable is tagged with a feature called `data_flow_root_node = 1`.
* The Target Labels: Every other node in the graph is assigned a target label called `data_flow_value`. If the variable is live at that specific node, the label is 1. If it is dead, the label is 0.

For machine learning applications, this structure is incredibly powerful. Instead of writing a pass that iteratively calculates sets across block boundaries, we simply pass the graph to a GNN. The GNN learns the structural data-flow pathways and control-flow relations, allowing it to predict the data_flow_value for every node simultaneously.

At a high level, this learning process is driven by message passing. During each iteration, every node aggregates information from its neighbors along control-flow and data-flow edges, gradually propagating signals across the graph. For liveness, this mirrors the behavior of classical backward data-flow analysis: information about future uses flows backward through control-flow edges, while dependencies between variables are captured through data-flow connections. After several rounds of propagation, each node’s representation encodes enough global context for the model to decide whether the variable is live at that point.

### A Note on Practicality: Why Learn Liveness?

It is worth emphasizing that, in a production compiler, liveness analysis would never be delegated to a neural network. The classical data-flow algorithm is deterministic, mathematically grounded, and extremely efficient. Replacing it is neither necessary nor desirable.

Instead, liveness analysis provides an ideal benchmark task. Because we can generate millions of perfectly labeled examples using a fast and exact algorithm, it allows us to evaluate the representational power of our machine learning pipeline. In particular, it helps answer a fundamental question: does a ProGraML graph truly encode the control-flow and data-flow structure of a program, and can a GNN learn to recover that information?

Evidence suggests that it can. As shown in the original ProGraML paper [1], GNNs trained on these graph representations achieve remarkably high accuracy on liveness prediction. This goes beyond a strong empirical result: it suggests the model is capturing how information actually flows through the program, rather than relying on superficial patterns.

---

## 3. Extracting Liveness in MLIR

Let’s look at a brief sequence of commands to illustrate how this works in practice. The exact commands may vary depending on your toolchain, but the overall workflow remains the same. We will take a standard MLIR file, convert it into a graph representation, and extract liveness information.

**Step 1: Prepare the Target MLIR**

First, ensure you have your MLIR code ready. You might generate this by lowering your code to a specific dialect like `linalg` or `stablehlo`. We use `mlir-opt` to canonicalize the code and prepare it for translation:

```bash
mlir-opt input.mlir -pass-pipeline="builtin.module(func.func(canonicalize))" > optimized.mlir
```

**Step 2: Convert MLIR to ProGraML**

Next, we use our translation toolchain to parse the MLIR operations and lower them into the ProGraML protobuf format. Under the hood, the builder traverses MLIR regions, blocks, and SSA values, mapping operations and values into graph nodes while encoding their relationships through typed control-flow, data-flow, and call edges:

```bash
# Example command using the SPHINX toolchain
./mlir_to_program optimized.mlir program_graph.pb
```

**Step 3: Generate Liveness Labels**

At this stage, we need to compute the ground-truth liveness information. This can be done either using your own implementation of the classical backward data-flow analysis, or by leveraging the existing ProGraML tooling.

For example, using the ProGraML dataset utilities, you can generate liveness labels as follows:

```bash
bazel run //tasks/dataflow/dataset:create_labels /path/to/graph/files liveness
```

This step applies the exact data-flow analysis discussed earlier and annotates the graph with `data_flow_root_node` and `data_flow_value` features.

By inspecting the resulting labeled graphs, you obtain a fully annotated dataset where each node is enriched with liveness information, ready to be used as supervised training data for a Graph Neural Network. This pipeline closes the loop between traditional compiler analysis and machine learning, using exact data-flow solutions to supervise graph-based models.

---

## 4. The GNN in Action: Predicting Liveness on MLIR

To see the final result of this pipeline, let’s look at a concrete example. We will use a trained GNN model to predict the liveness of a specific SSA value generated within a small MLIR function.

Figure 2 displays our starting point: a simple MLIR arithmetic function on the left, and its corresponding ProGraML graph representation on the right, generated by our builder.

<p align="center">
  <img src="images/Chapter3_LivenessGNN.png" alt="ProGraML Graph" width="95%">
  <br>
  <em>Figure 2: Translating an MLIR function to its ProGraML graph representation. This graph accurately preserves all Control and Data Flow dependencies, which is crucial for learning program semantics.</em>
</p>

In this scenario, we are interested in tracking the liveness of value `%0` (the result of the addition). In the ProGraML graph, the node corresponding to the `arith.addi` operation is our `data_flow_root_node`. We tell the model: "Track the variable created here."

With the input graph generated and the target variable selected, we pass it into our trained GNN for inference:

```bash
# Run inference using the trained GNN model
python3 run_gnn_inference.py --model=liveness_model.pt --graph=simple_math_graph.pb
```

The model evaluates the structural and data-flow pathways of the graph and outputs a probability score for every operation node, predicting whether `%0` is live at that point. The output looks something like this:

```json
{
  "target_variable": "%0 (from arith.addi)",
  "predictions": [
    {
      "operation": "arith.addi %arg0, %arg1 : i32",
      "is_root": true,
      "live_probability": 0.01,
      "predicted_state": "Dead"
    },
    {
      "operation": "arith.muli %0, %arg1 : i32",
      "is_root": false,
      "live_probability": 0.99,
      "predicted_state": "Live"
    },
    {
      "operation": "func.return %1 : i32",
      "is_root": false,
      "live_probability": 0.02,
      "predicted_state": "Dead"
    }
  ]
}
```

The GNN accurately captures the semantics of the MLIR program without executing it or explicitly solving data-flow equations.

* It assigns a high probability (99%) that `%0` is live right before the `arith.muli` operation, correctly leveraging the data-flow edge that connects the defining and consuming operations.
* It also recognizes that after `arith.muli` executes, `%0` is never used again. As a result, the predicted probability drops to `2%` at the `func.return` operation, correctly identifying the variable as dead.

By bridging MLIR and ProGraML, we transform a classical compiler analysis into a learned inference task, demonstrating how program semantics can be recovered directly from graph structure.

---

## Conclusion: Bridging the Gap Between Compilers and AI

Over the course of this three-part series, we have moved from the theoretical foundations of program representation to the practical application of machine learning on modern compiler infrastructure.

In [Chapter 1: Understanding ProGraML](Chapter-1), we introduced ProGraML and showed how it moves beyond linear text or syntax trees to capture the rich, multi-dimensional structure of programs. In [Chapter 2: From MLIR to ProGraML](Chapter-2), we explored the flexibility of MLIR and demonstrated how lowering its dialects into graph representations creates a powerful interface between compiler systems and machine learning. Finally, in [this chapter](Chapter-3), we applied this pipeline to liveness analysis, showing that this approach is not merely conceptual. The resulting graphs faithfully encode semantic, data-flow, and control-flow relationships, enabling a Graph Neural Network to accurately recover the behavior of a classical compiler analysis.

While liveness serves as an example of the kinds of tasks that can be solved with stochastic models, the true promise of such approaches lies in tackling problems that resist deterministic solutions. Tasks such as [heuristic optimization](https://homepages.dcc.ufmg.br/~fernando/publications/papers/FaustinoCC21.pdf), [profiling inference](https://homepages.dcc.ufmg.br/~fernando/publications/papers/FrohlichOOPSLA26.pdf), and [binary diffing](https://homepages.dcc.ufmg.br/~fernando/publications/papers/SAS07.pdf) stand to benefit from models that can reason over complex program structure in ways that hand-engineered analyses cannot easily replicate.

## References

[1] Cummins, C., Fisches, Z.V., Ben-Nun, T., Hoefler, T., O’Boyle, M.F.P. &amp; Leather, H.. (2021). ProGraML: A Graph-based Program Representation for Data Flow Analysis and Compiler Optimizations. <i>Proceedings of the 38th International Conference on Machine Learning</i>, in <i>Proceedings of Machine Learning Research</i> 139:2244-2253. Available from [link](https://proceedings.mlr.press/v139/cummins21a.html).

[2] Lattner, C., Amini, M., Bondhugula, U., Cohen, A., Davis, A., Pienaar, J., … Zinenko, O. (2021, February 27). MLIR: Scaling compiler infrastructure for domain specific computation. 2021 IEEE/ACM International Symposium on Code Generation and Optimization (CGO). Presented at the 2021 IEEE/ACM International Symposium on Code Generation and Optimization (CGO), Seoul, Korea (South). Available from [link](https://doi.org/10.1109/CGO51591.2021.9370308).

[3] Aho, A. V., Lam, M. S., Sethi, R., & Ullman, J. D. (2006). Compilers: Principles, Techniques, and Tools (2nd ed.). Pearson.