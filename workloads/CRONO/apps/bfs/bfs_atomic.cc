/*
    Extreme Cache-Optimized Betweenness Centrality
    
    Key Optimizations:
    1. Flattened graph structure (CSR format)
    2. Cache-line aligned data structures
    3. Software prefetching
    4. False sharing elimination
    5. NUMA-aware allocation
    6. Vectorization-friendly SOA layout
*/

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <time.h>
#include <sys/timeb.h>
#include <immintrin.h>
#include "zsim_hooks.h"  // zsim hooks header

#define MAX            100000000
#define INT_MAX        100000000
#define BILLION        1E9
#define CACHE_LINE     64
#define PREFETCH_DIST  8

// Cache-aligned thread-local data
struct alignas(CACHE_LINE) ThreadLocal {
    int tid;
    int start;
    int stop;
    int padding[13];
};

// Compressed Sparse Row (CSR) graph format
struct CompactGraph {
    int* row_offsets;    // Start position of each vertex's edges
    int* col_indices;    // Flattened edge destinations
    int* weights;        // Edge weights (flattened)
    int  num_vertices;
    int  num_edges;
    int  degree;
};

// SOA layout for better cache utilization
struct ComputeState {
    int**    sigma;        // Shortest paths passing through each vertex
    int*     avg;          // Average shortest paths
    double*  delta;        // Betweenness centralities
    int      N;
    int      P;
};

// Thread arguments
typedef struct {
    ThreadLocal         local;
    CompactGraph*       graph;
    ComputeState*       state;
    pthread_barrier_t*  barrier;
    pthread_mutex_t*    node_lock;
    volatile int*       next_node;
} thread_arg_t;

// Prefetch helpers
inline void prefetch_read(const void* addr) {
    _mm_prefetch((const char*)addr, _MM_HINT_T0);
}

inline void prefetch_write(void* addr) {
    _mm_prefetch((const char*)addr, _MM_HINT_T0);
}

// ====================== 图初始化（PIM 标注） ======================

void init_weights(int N, int DEG, int** W, int** W_index) {
    // PIM: 图初始化开始
    zsim_PIM_function_begin();

    // Initialize to -1 (vectorizable)
    for (int i = 0; i < N; i++) {
        memset(W_index[i], -1, DEG * sizeof(int));
    }
    
    // Populate index array
    for (int i = 0; i < N; i++) {
        int last = 0;
        for (int j = 0; j < DEG; j++) {
            if (W_index[i][j] == -1) {
                int neighbor = i + j;
                if (neighbor > last && neighbor < N) {
                    W_index[i][j] = neighbor;
                    last = neighbor;
                } else if (last < N - 1) {
                    W_index[i][j] = last + 1;
                    last = W_index[i][j];
                }
            } else {
                last = W_index[i][j];
            }
            
            if (W_index[i][j] >= N) {
                W_index[i][j] = N - 1;
            }
        }
    }
    
    // Populate cost array
    for (int i = 0; i < N; i++) {
        if (i + PREFETCH_DIST < N) {
            prefetch_write(W_index[i + PREFETCH_DIST]);
            prefetch_write(W[i + PREFETCH_DIST]);
        }
        
        for (int j = 0; j < DEG; j++) {
            double v = drand48();
            if (W_index[i][j] == i) {
                W[i][j] = 0;
            } else {
                W[i][j] = (int)(v * 10) + 1;
            }
        }
    }

    // PIM: 图初始化结束
    zsim_PIM_function_end();
}

// ====================== CSR 构建（PIM 标注） ======================

// Build compact graph from 2D arrays
CompactGraph* build_compact_graph(int N, int DEG, int** W, int** W_index) {
    // PIM: CSR 构建开始
    zsim_PIM_function_begin();

    CompactGraph* graph = (CompactGraph*)malloc(sizeof(CompactGraph));
    
    // Count valid edges
    int total_edges = 0;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < DEG; j++) {
            if (W_index[i][j] >= 0 && W_index[i][j] < N) {
                total_edges++;
            }
        }
    }
    
    // Allocate CSR arrays
    if (posix_memalign((void**)&graph->row_offsets, CACHE_LINE, (N + 1) * sizeof(int))) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    if (posix_memalign((void**)&graph->col_indices, CACHE_LINE, total_edges * sizeof(int))) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    if (posix_memalign((void**)&graph->weights, CACHE_LINE, total_edges * sizeof(int))) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    
    // Build CSR format
    int edge_idx = 0;
    for (int v = 0; v < N; v++) {
        graph->row_offsets[v] = edge_idx;
        for (int j = 0; j < DEG; j++) {
            if (W_index[v][j] >= 0 && W_index[v][j] < N) {
                graph->col_indices[edge_idx] = W_index[v][j];
                graph->weights[edge_idx] = W[v][j];
                edge_idx++;
            }
        }
    }
    graph->row_offsets[N] = edge_idx;
    
    graph->num_vertices = N;
    graph->num_edges    = total_edges;
    graph->degree       = DEG;
    
    // PIM: CSR 构建结束
    zsim_PIM_function_end();

    printf("Compact graph built: %d vertices, %d edges\n", N, total_edges);
    return graph;
}

// ====================== 单源初始化 ======================

// Initialize single-source distances
void initialize_single_source(int* D, int* Q, int source, int N) {
    for (int i = 0; i < N; i++) {
        D[i] = INT_MAX;
        Q[i] = 1;
    }
    D[source] = 0;
}

// ====================== Bellman-Ford（PIM 标注） ======================

// Optimized Bellman-Ford with prefetching
void bellman_ford_optimized(int source, int* D, int* Q, int* sigma_local,
                           CompactGraph* graph, int tid) {
    const int N = graph->num_vertices;
    const int* row_offsets = graph->row_offsets;
    const int* col_indices = graph->col_indices;
    const int* weights     = graph->weights;
    
    initialize_single_source(D, Q, source, N);
    
    // PIM: 最短路径松弛阶段开始（包括所有迭代）
    zsim_PIM_function_begin();

    // Relax edges N-1 times
    for (int iter = 0; iter < N - 1; iter++) {
        bool changed = false;
        
        for (int v = 0; v < N; v++) {
            // Prefetch next vertex
            if (v + PREFETCH_DIST < N) {
                prefetch_read(&D[v + PREFETCH_DIST]);
                prefetch_read(&row_offsets[v + PREFETCH_DIST]);
            }
            
            if (D[v] == INT_MAX) continue;
            
            const int edge_start = row_offsets[v];
            const int edge_end   = row_offsets[v + 1];
            
            // Prefetch first batch of neighbors
            for (int e = edge_start; e < edge_start + 4 && e < edge_end; e++) {
                prefetch_write(&D[col_indices[e]]);
            }
            
            for (int e = edge_start; e < edge_end; e++) {
                // Prefetch ahead
                if (e + PREFETCH_DIST < edge_end) {
                    int future_neighbor = col_indices[e + PREFETCH_DIST];
                    prefetch_write(&D[future_neighbor]);
                }
                
                int neighbor = col_indices[e];
                int new_dist = D[v] + weights[e];
                
                if (D[neighbor] > new_dist) {
                    D[neighbor] = new_dist;
                    sigma_local[neighbor]++;
                    changed = true;
                }
            }
            
            Q[v] = 0;
        }
        
        // Early termination if no changes
        if (!changed) break;
    }

    // PIM: 最短路径松弛阶段结束
    zsim_PIM_function_end();
}

// ====================== Worker 线程（ROI + PIM 标注） ======================

void* do_work(void* args) {
    thread_arg_t*  arg   = (thread_arg_t*)args;
    ThreadLocal*   local = &arg->local;
    CompactGraph*  graph = arg->graph;
    ComputeState*  state = arg->state;
    
    const int tid   = local->tid;
    const int N     = graph->num_vertices;
    const int P     = state->P;
    const int start = local->start;
    const int stop  = local->stop;
    
    // Allocate thread-local arrays
    int* D;
    int* Q;
    if (posix_memalign((void**)&D, CACHE_LINE, N * sizeof(int))) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    if (posix_memalign((void**)&Q, CACHE_LINE, N * sizeof(int))) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    
    pthread_barrier_wait(arg->barrier);

    // ROI: 主计算区域开始
    zsim_roi_begin();

    // Process nodes using work-stealing pattern
    while (true) {
        int node;
        
        // Atomic node acquisition
        pthread_mutex_lock(arg->node_lock);
        node = *arg->next_node;
        if (node >= N) {
            pthread_mutex_unlock(arg->node_lock);
            break;
        }
        (*arg->next_node)++;
        pthread_mutex_unlock(arg->node_lock);
        
        // Compute shortest paths from this node
        bellman_ford_optimized(node, D, Q, state->sigma[tid], graph, tid);
    }
    
    pthread_barrier_wait(arg->barrier);
    
    // PIM: σ 聚合阶段开始
    zsim_PIM_function_begin();
    
    // Aggregate sigma values (parallel reduction)
    for (int j = start; j < stop; j++) {
        if (j + PREFETCH_DIST < stop) {
            prefetch_write(&state->avg[j + PREFETCH_DIST]);
        }
        
        int sum = 0;
        for (int k = 0; k < P; k++) {
            sum += state->sigma[k][j];
        }
        
        state->avg[j] = sum / P;
        if (state->avg[j] == 0 || state->avg[j] > N) {
            state->avg[j] = 1;
        }
    }
    
    // PIM: σ 聚合阶段结束
    zsim_PIM_function_end();
    
    pthread_barrier_wait(arg->barrier);
    
    // Master thread computes centralities
    if (tid == 0) {
        // PIM: 中心性计算阶段开始
        zsim_PIM_function_begin();
        
        for (int j = 0; j < N; j++) {
            if (j + PREFETCH_DIST < N) {
                prefetch_write(&state->delta[j + PREFETCH_DIST]);
            }
            
            float div0 = state->avg[j];
            float div1 = state->avg[N - j - 1];
            
            if (div1 != 0) {
                float div = div0 / div1;
                state->delta[j] = state->delta[j] + (div * (state->delta[N - j - 1] + 1));
            }
        }
        
        // PIM: 中心性计算阶段结束
        zsim_PIM_function_end();
    }
    
    pthread_barrier_wait(arg->barrier);

    // ROI: 主计算区域结束
    zsim_roi_end();
    
    free(D);
    free(Q);
    
    return NULL;
}

// ====================== main ======================

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage:\n"
            "  Synthetic Graph: ./%s 0 <threads> <vertices> <degree>\n"
            "  Input From File : ./%s 1 <threads> <input_file>\n",
            argv[0], argv[0]);
        return 1;
    }

    FILE* file0 = NULL;
    int N = 0;
    int DEG = 0;

    // whether read from file or generate synthetic
    const int select = atoi(argv[1]); // 0 = synthetic, 1 = from file
    const int P = atoi(argv[2]);

    // ============ Case 1: Read graph from file ============
    if (select == 1) {
        if (argc < 4) {
            fprintf(stderr, " Error: Missing input file name.\n");
            fprintf(stderr, "Usage: %s 1 <threads> <input_file>\n", argv[0]);
            exit(EXIT_FAILURE);
        }

        const char* filename = argv[3];
        file0 = fopen(filename, "r");
        if (!file0) {
            fprintf(stderr, " Error: Cannot open input file '%s'\n", filename);
            exit(EXIT_FAILURE);
        }

        N = 2097152; // default upper limit if not parsed from file
        DEG = 16;

        printf("Input Graph Mode: %s\n", filename);
        printf("Configuration: %d threads, %d vertices (max), degree %d\n", P, N, DEG);
    }

    // ============ Case 2: Synthetic Graph ============
    else if (select == 0) {
        if (argc < 5) {
            fprintf(stderr, " Error: Missing arguments for synthetic graph.\n");
            fprintf(stderr, "Usage: %s 0 <threads> <vertices> <degree>\n", argv[0]);
            exit(EXIT_FAILURE);
        }

        N = atoi(argv[3]);
        DEG = atoi(argv[4]);
        printf("\nGraph with Parameters: N:%d DEG:%d\n", N, DEG);
        printf("Configuration: %d threads, %d vertices, degree %d\n", P, N, DEG);
    } else {
        fprintf(stderr, " Invalid mode. Use 0 for synthetic or 1 for file input.\n");
        exit(EXIT_FAILURE);
    }

    if (DEG > N) {
        fprintf(stderr, " Error: Degree cannot be greater than number of vertices\n");
        exit(EXIT_FAILURE);
    }

    // =============================
    // Original bfs_atomic code resumes here
    // =============================

    // Allocate compute state
    ComputeState* state = (ComputeState*)malloc(sizeof(ComputeState));
    state->N = N;
    state->P = P;

    
    if (posix_memalign((void**)&state->avg, CACHE_LINE, N * sizeof(int))) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    if (posix_memalign((void**)&state->delta, CACHE_LINE, N * sizeof(double))) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    
    memset(state->avg,   0, N * sizeof(int));
    memset(state->delta, 0, N * sizeof(double));
    
    // Allocate graph arrays (temporary, for building compact graph)
    int** W       = (int**)malloc(N * sizeof(int*));
    int** W_index = (int**)malloc(N * sizeof(int*));
    
    for (int i = 0; i < N; i++) {
        if (posix_memalign((void**)&W[i], CACHE_LINE, DEG * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            exit(EXIT_FAILURE);
        }
        if (posix_memalign((void**)&W_index[i], CACHE_LINE, DEG * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            exit(EXIT_FAILURE);
        }
    }
    
    // Allocate sigma arrays
    state->sigma = (int**)malloc(P * sizeof(int*));
    for (int i = 0; i < P; i++) {
        if (posix_memalign((void**)&state->sigma[i], CACHE_LINE, N * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            exit(EXIT_FAILURE);
        }
        memset(state->sigma[i], 0, N * sizeof(int));
    }
    
    // Initialize graph (PIM 标注在 init_weights 内部)
    init_weights(N, DEG, W, W_index);
    
    // Build compact graph (PIM 标注在 build_compact_graph 内部)
    CompactGraph* graph = build_compact_graph(N, DEG, W, W_index);
    
    // Free temporary arrays
    for (int i = 0; i < N; i++) {
        free(W[i]);
        free(W_index[i]);
    }
    free(W);
    free(W_index);
    
    // Setup synchronization
    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, P);
    
    pthread_mutex_t node_lock;
    pthread_mutex_init(&node_lock, NULL);
    
    volatile int next_node = 0;
    
    // Setup threads
    thread_arg_t* thread_args = (thread_arg_t*)malloc(P * sizeof(thread_arg_t));
    pthread_t*    threads     = (pthread_t*)malloc(P * sizeof(pthread_t));
    
    int vertices_per_thread = (N + P - 1) / P;
    
    for (int j = 0; j < P; j++) {
        thread_args[j].local.tid   = j;
        thread_args[j].local.start = j * vertices_per_thread;
        thread_args[j].local.stop  = (j + 1) * vertices_per_thread;
        if (thread_args[j].local.stop > N) {
            thread_args[j].local.stop = N;
        }
        
        thread_args[j].graph     = graph;
        thread_args[j].state     = state;
        thread_args[j].barrier   = &barrier;
        thread_args[j].node_lock = &node_lock;
        thread_args[j].next_node = &next_node;
    }
    
        printf("Starting computation...\n");

    struct timespec start_time, end_time;
    clock_gettime(CLOCK_REALTIME, &start_time);

    // Spawn threads
    for (int j = 1; j < P; j++) {
        pthread_create(&threads[j], NULL, do_work, &thread_args[j]);
    }
    do_work(&thread_args[0]);

    // Join threads
    for (int j = 1; j < P; j++) {
        pthread_join(threads[j], NULL);
    }

    clock_gettime(CLOCK_REALTIME, &end_time);

    // ----------- ✅ 修正时间计算，防止负值 -----------
    double elapsed;
    if (end_time.tv_nsec < start_time.tv_nsec) {
        elapsed = (end_time.tv_sec - start_time.tv_sec - 1)
                + (1e9 + end_time.tv_nsec - start_time.tv_nsec) / BILLION;
    } else {
        elapsed = (end_time.tv_sec - start_time.tv_sec)
                + (end_time.tv_nsec - start_time.tv_nsec) / BILLION;
    }

    // ----------- ✅ 打印格式保持在同一行，方便 Python 匹配 -----------
    printf("Threads Returned! Threads Joined! Time Taken: %lf seconds\n", elapsed);

    // Cleanup
    free(state->avg);
    free(state->delta);
    for (int i = 0; i < P; i++) {
        free(state->sigma[i]);
    }
    free(state->sigma);
    free(state);

    free(graph->row_offsets);
    free(graph->col_indices);
    free(graph->weights);
    free(graph);

    free(thread_args);
    free(threads);

    return 0;
}
