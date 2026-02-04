# From MLIR to ProGraML

**Status:** *Draft / Under Review*

---

## Introduction: Why MLIR?

In [Chapter 1](Chapter-1), we established that **ProGraML** [1] is a powerful graph representation for learning over code. However, a representation is only as good as the information you feed into it.

The original ProGraML implementation targets **[LLVM-IR](https://llvm.org/docs/LangRef.html)**. While LLVM is the industry standard for code generation, it was designed for *execution*, not *learning*. To generate efficient machine code, LLVM aggressively **"lowers"** high-level concepts into low-level instructions, a design choice that is ideal for code generation but suboptimal for learning-based analysis.

### The "Lowering" Problem

When a high-level language (e.g., C++) or a high-level IR produced by machine learning frameworks such as TensorFlow is lowered to LLVM-IR, much of the original semantic structure is discarded or obscured. Some examples include:

*	**Loops become "Spaghetti Code":** High-level `for` loops are broken down into primitive comparisons and conditional branches ([gotos](https://en.wikipedia.org/wiki/Goto)). A neural network looking at LLVM-IR must "reverse engineer" the control flow graph to realize it is looking at a loop.
*  **Data Structures vanish:** Multi-dimensional arrays (tensors) are flattened into raw memory pointers (e.g., `i8*`). The model loses the concept of dimensions, shapes, and strides.
*  **Parallelism is lost:** Explicit parallel constructs are often serialized or lowered to opaque runtime calls. For instance, structured parallelism in the **[`omp`](https://mlir.llvm.org/docs/Dialects/OpenMPDialect/)** dialect (e.g., `omp.parallel` or `omp.wsloop`) is lowered into generic function calls to a runtime library (like `__kmpc_fork_call`), completely hiding the parallel intent from the learning model.

As a result, learning-based models must infer high-level semantics from representations that were never designed to preserve them. As noted in the **[MLIR Paper](https://ieeexplore.ieee.org/document/9370308)** [2], "premature lowering is the root of all evil". Once structure is lost, recovering it is fragile and difficult.

### A Higher-Level IR

This is where **[MLIR](https://mlir.llvm.org/)** (Multi-Level Intermediate Representation) comes in.

Unlike LLVM-IR, which forces everything into a "one size fits all" low-level abstraction, MLIR is designed to retain high-level semantics. It allows us to represent a program at multiple levels of abstraction through a structured sequence of dialects.

By generating ProGraML graphs from **MLIR** instead of LLVM, the neural network can see the "best of both worlds":

*	It sees the **High-Level Structure** (e.g., `affine.for` loops and `linalg.matmul` operations) before they are destroyed.
*	It sees the **Low-Level Flow** (arithmetic and branches) where necessary.

From a machine learning perspective, this design choice improves the model’s [**inductive bias**](https://en.wikipedia.org/wiki/Inductive_bias). By exposing structured program semantics directly in the graph, we reduce the burden on the GNN to infer high-level constructs from low-level artifacts, allowing its capacity to focus on program analysis rather than semantic reconstruction.

In this chapter, we will explore what MLIR is, how it represents code, and how we engineered a translation pipeline that systematically converts MLIR dialects into the ProGraML format while preserving semantic structure.

---

## 1. What is MLIR?

At first glance, [MLIR](https://mlir.llvm.org/) looks similar to LLVM-IR: it uses [SSA](https://en.wikipedia.org/wiki/Static_single_assignment_form) (Static Single Assignment) values, blocks, and a textual format. However, its philosophy is fundamentally different.

Traditional compiler IRs typically define a fixed set of instructions (such as `add`, `load`, `store`). If you want to represent something more abstract (like a matrix multiplication), it must be encoded indirectly as a function call or a compiler [intrinsic](https://en.wikipedia.org/wiki/Intrinsic_function).

MLIR abandons the idea of a fixed instruction set. Instead, it introduces **[Dialects](https://mlir.llvm.org/docs/LangRef/#dialects)**.

### The Dialect System
MLIR is not a single language; rather, it is an infrastructure for defining   *many* languages that can coexist in the same file. A **dialect** is essentially a namespace that defines its own semantics through custom **[Operations](https://mlir.llvm.org/docs/LangRef/#operations)** (Ops), **[Attributes](https://mlir.llvm.org/docs/LangRef/#attributes)**, and **[Types](https://mlir.llvm.org/docs/LangRef/#type-system)**. MLIR provides a set of core built-in dialects that follow this structure, each focusing on a specific domain. Below are some of them:

* **The [`arith`](https://mlir.llvm.org/docs/Dialects/ArithOps/) Dialect:** Defines standard math like `arith.addi` (add integer).
* **The [`affine`](https://mlir.llvm.org/docs/Dialects/Affine/) Dialect:** Defines high-level loops and memory access patterns optimized for polyhedral analysis (e.g., `affine.for`).
* **The [`linalg`](https://mlir.llvm.org/docs/Dialects/Linalg/) Dialect:** Defines linear algebra operations like `linalg.matmul` on tensors.
* **The [`scf`](https://mlir.llvm.org/docs/Dialects/SCFDialect/) Dialect:** Defines structured control flow (e.g., `scf.if`, `scf.while`).

### Mixing Abstractions

The key strength of MLIR is that these dialects can coexist within the same program. A single function can contain high-level tensor operations *side-by-side* with low-level pointer arithmetic.

This capability is what enables [**Progressive Lowering**](https://mlir.llvm.org/docs/Tutorials/Toy/Ch-5/). Instead of dropping from C++ straight to assembly in one giant leap (losing much of the original structure), MLIR allows compilers to lower the code step-by-step:

1.  Start with high-level compute dialects such as **[`stablehlo`](https://openxla.org/stablehlo)** or **[`tosa`](https://mlir.llvm.org/docs/Dialects/TOSA/)**, which encode domain-level tensor computations (e.g., convolutions, reductions) with rich semantic meaning.
2.  Lower to **`linalg`**, which represents structured tensor computations in a form amenable to loop-based transformations.
3.  Lower to **`affine`**, introducing statically analyzable loop nests and memory access patterns.
4.  Lower to **`scf`**, generalizing to structured control flow.
5.  Finally, lower to **[`llvm`](https://mlir.llvm.org/docs/Dialects/LLVM/)**, where computation is expressed in terms of pointers, loads, stores, and branches.

This creates natural points for extracting program representations at **Steps 1 and 2**, where rich semantic information is still explicit, before later transformations reduce computation to low-level memory operations (Figure 1).

<p align="center">
  <img src="images/Chapter2_ProgressiveLowering.png" alt="ProGraML Graph" width="70%">
  <br>
  <em>Figure 1: Example MLIR lowering paths showing dialect-to-dialect legalizations. Semantic-rich compute dialects (StableHLO, TOSA, Linalg, Tensor) are progressively transformed into structured control flow, explicit memory representations, and target-specific IRs. Earlier stages in this process provide natural points for extracting program representations before high-level structure is lowered away.</em>
</p>

---

## 2. Visualizing the Input: C vs. MLIR

To make this difference clearer, let's look directly at the code. Below is a comparison of a simple matrix multiplication kernel in C and its equivalent representation in the **MLIR `affine` dialect**.

### The C Source

This is the high-level intent we start with: three nested loops iterating over 2D arrays.

```cpp
void matmul(float* A, float* B, float* C, int N) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      for (int k = 0; k < N; k++) {
        C[i * N + j] += A[i * N + k] * B[k * N + j];
      }
    }
  }
}

```

### The MLIR Representation (`affine` Dialect)

When lowered to MLIR's **`affine`** dialect, the structure remains intact. Unlike LLVM-IR, which lowers this into basic blocks, branches, and scalar pointer arithmetic instructions, MLIR can preserve **loops as first-class operations** with regions, making iteration structure part of the IR semantics rather than an emergent pattern in control flow.

MLIR can preserve **loops as first-class operations** in structured control-flow dialects such as affine and scf.

```mlir
func.func @matmul(%A: memref<?x?xf32>, %B: memref<?x?xf32>, %C: memref<?x?xf32>, %N: index) {
  // "affine.for" preserves the loop structure explicitly	
  affine.for %i = 0 to %N {
    affine.for %j = 0 to %N {
      affine.for %k = 0 to %N {
        // "memref" (memory reference) preserves array dimensions and types
        %a_val = affine.load %A[%i, %k] : memref<?x?xf32>
        %b_val = affine.load %B[%k, %j] : memref<?x?xf32>
        %c_val = affine.load %C[%i, %j] : memref<?x?xf32>

        %res   = arith.mulf %a_val, %b_val : f32
        %new_c = arith.addf %c_val, %res   : f32

        affine.store %new_c, %C[%i, %j] : memref<?x?xf32>
      }
    }
  }

  return
}

```

### Why This Matters for Program Representations

Notice three critical features in the MLIR code above that are invaluable for our ProGraML graphs:

1. **Explicit Structure:** The `affine.for` operation creates a **[Region](https://mlir.llvm.org/docs/LangRef/#regions)** (the code inside the braces). In our graph, this allows us to represent the loop as a hierarchical node containing its body, rather than a tangled web of goto-like branches.
2. **Typed Memory Access:** Instead of raw pointers (`i8*`), we have `memref<?x?xf32>`. The model immediately knows it is dealing with a 2D floating-point array, rather than an unstructured sequence of bytes.
3. **Structured Indices:** The access pattern `[%i, %k]` is explicit. In LLVM, this would be a sequence of `mul` and `add` instructions calculating a linear offset. In MLIR, the geometric relationship is preserved.

Capturing programs at this level yields graphs that are structurally richer and easier to reason about than those derived from lower-level IRs.

---

## 3. Translating MLIR to ProGraML

Now that we understand the input, how do we actually convert it into a graph?

The core challenge is an representational mismatch. MLIR is a **recursive hierarchical tree** (Modules &rarr; Functions &rarr; Operations &rarr; Regions &rarr; Blocks &rarr; Operations), whereas ProGraML represents programs as a **directed graph** designed for data flow and control flow relationships.

To bridge this gap, we engineered a C++ tool, [mlir-to-programl](https://github.com/lac-dcc/sphinx), which traverses the MLIR structure and systematically constructs the graph node-by-node.

### The Mapping Logic

We established a direct mapping between MLIR concepts and ProGraML nodes. This ensures that the graph representation remains faithful to the original semantics:

| MLIR Concept | ProGraML Node Type | Description |
| :---: | :---: | --- |
| **Operation** | **Instruction** | Represents computation (e.g., `arith.addf`, `affine.load`). |
| **Value** (SSA) | **Variable** | Represents data flow. These are the results of operations or block arguments. |
| **Attribute** | **Constant** | Static values embedded in the code, like integer literals, tensor shapes, or loop bounds. |

### Handling Structure and Control Flow

The most critical aspect of the translation is correctly assigning edge types so that the resulting graph preserves the program’s execution semantics. We distinguish three primary categories of edges:

1. **Data Edges:** These edges are derived from MLIR’s SSA use-def chains and represent data dependencies between operations. For an operation such as `%res = arith.addf %a, %b`, we generate edges %a &rarr; addf, %b &rarr; addf, and addf &rarr; %res, linking operand values to the producing operation and the operation to its result.

2. **Control Flow Edges:** Model execution ordering and control flow relationships in the program. They capture both the sequential order of operations within a block and the transfer of control between blocks.
	* **Intra-block:** Operations are connected sequentially within a block (Operation `A` &rarr; Operation `B`) to represent program order.
	* **Inter-block:** Terminator operations (e.g., `cf.cond_br`) are connected to the entry instructions of successor blocks, capturing branch and loop structure.

3. **Call Edges:** When a function call operation (e.g., `func.call`) is encountered, we introduce inter procedural edges that connect the call instruction to the entry node of the callee function, and from the callee’s exit points back to the call site. This enables the graph to encode inter procedural control and data dependencies.


### From Source Code to Structured Graph Representation via MLIR: An Example

Figure 2 shows how a small multi-function C program is represented across different stages of the compilation stack.

Starting from C source code, the program is lowered into MLIR, where operations, types, and program structure are made explicit. Function boundaries, calls, and execution dependencies are represented as structured IR operations and SSA relationships rather than remaining implicit in language syntax. From this MLIR form, a ProGraML graph is then constructed. The figure makes visible how data dependencies, control sequencing, and inter-procedural calls are encoded in the graph, and how structural properties present in MLIR are reflected in the resulting representation.

<p align="center">
  <img src="images/Chapter2_Overview.png" alt="ProGraML Graph" width="80%">
  <br>
  <em>Figure 2: Progression from C source code (top left) through MLIR intermediate representation (top right) to the resulting ProGraML graph (bottom). The example shows a helper function, @square, invoked by a main function, @compute. The legend identifies the modeled relationship types: data flow (red), control flow (blue), and call (green) edges. The [external] node serves as the root of the graph.</em>
</p>

### The Tool: `mlir-to-programl`

We implemented the [Converter](https://github.com/lac-dcc/sphinx) using the MLIR C++ API. It utilizes a **[Walker](https://mlir.llvm.org/docs/Tutorials/UnderstandingTheIRStructure/#walkers)** pattern to traverse the IR efficiently, making sure each operation is visited and translated into its graph representation.

At a high level, the translation logic follows the structure below (shown as conceptual pseudocode):

```cpp
// Simplified view of the GraphBuilder logic
void GraphBuilder::Visit(mlir::Operation* op) {
  // 1. Create the Instruction node
  Node* instNode = graph.AddInstruction(op->getName());

  // 2. Handle Data Flow (Operands & Results)
  for (Value operand : op->getOperands()) {
    Node* varNode = GetOrAddVariable(operand);
    graph.AddDataEdge(varNode, instNode); // Input
  }
  for (Value result : op->getResults()) {
    Node* varNode = GetOrAddVariable(result);
    graph.AddDataEdge(instNode, varNode); // Output
  }

  // 3. Handle Control Flow (Sequencing)
  if (Node* prevInst = GetPreviousInstructionInBlock()) {
    graph.AddControlEdge(prevInst, instNode);
  }

  // 4. Handle Function Calls (Inter-procedural)
  if (auto callOp = dyn_cast<CallOpInterface>(op)) {
    if (Node* targetFunc = GetFunctionNode(callOp.getCallee())) {
      graph.AddCallEdge(instNode, targetFunc);
    }
  }

  // 5. Recurse into Regions (Preserving Hierarchy)
  for (Region& region : op->getRegions()) {
    TraverseRegion(region);
  }
}

```

This traversal strategy ensures that structural and semantic information present in MLIR, including SSA dependencies, control flow structure, and dialect specific attributes such as loop bounds or tensor dimensions, is systematically reflected in the resulting graph.

---

## 4. Quick Start

Here is how to configure the environment, build the tool, and generate your first graphs.

### Build Instructions

1. **Configure LLVM Path:**
The build system expects to find your LLVM installation to link against the MLIR libraries. By default, it looks in `$HOME/llvm_install`.
If your LLVM is installed in a different location, you must export the path before building:
```bash
export CMAKE_PREFIX_PATH=/path/to/your/llvm/lib/cmake:$CMAKE_PREFIX_PATH

```

2. **Build:**
Clone the repository and compile the project using standard CMake commands:
```bash
git clone https://github.com/lac-dcc/sphinx
cd mlir-to-programl
mkdir build && cd build
cmake ..
make -j8

```

### Usage

The tool supports two modes of operation: processing a single file or converting an entire dataset at once.

1. **Single File Mode:**
Converts a single MLIR file. If you omit the output path, the tool defaults to replacing the input extension with `.ProgramGraph.pb`.
```bash
./mlir-to-programl <input.mlir> [output.ProgramGraph.pb]

```

2. **Dataset Mode:**
To process large batches of code, simply point the tool at a directory. It will detect the folder input and automatically convert all contained MLIR files.
```bash
./mlir-to-programl <dataset_folder>

```

### Visualization

To see what the graph actually looks like, you can use the ProGraML Python API or standard graph visualization tools. A simple way to check the output structure is to convert it to DOT format and render it:

```bash
# Assuming you have the ProGraML CLI tools installed
programl2dot < matmul.ProgramGraph.pb | dot -Tpng -o matmul.png

```

Open `matmul.png`, and you will see the hierarchical structure we discussed: loops represented as regions, data flowing through typed edges, and operations preserving their high-level semantics.

In the next chapter, we put these graphs to use by training a model on Liveness Analysis, using it as a case study to evaluate how well the ProGraML representation supports learning classical compiler analyses.

[**Next: Chapter 3 - Applications: Liveness Analysis -\>**](Chapter-3)

## References

[1] Cummins, C., Fisches, Z.V., Ben-Nun, T., Hoefler, T., O’Boyle, M.F.P. &amp; Leather, H.. (2021). ProGraML: A Graph-based Program Representation for Data Flow Analysis and Compiler Optimizations. <i>Proceedings of the 38th International Conference on Machine Learning</i>, in <i>Proceedings of Machine Learning Research</i> 139:2244-2253. Available from [link](https://proceedings.mlr.press/v139/cummins21a.html).

[2] Lattner, C., Amini, M., Bondhugula, U., Cohen, A., Davis, A., Pienaar, J., … Zinenko, O. (2021, February 27). MLIR: Scaling compiler infrastructure for domain specific computation. 2021 IEEE/ACM International Symposium on Code Generation and Optimization (CGO). Presented at the 2021 IEEE/ACM International Symposium on Code Generation and Optimization (CGO), Seoul, Korea (South). Available from [link](https://doi.org/10.1109/CGO51591.2021.9370308).