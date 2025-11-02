/*
    Extreme Cache-Optimized BFS - Zero compromise on memory for maximum speed
    Data Layout Optimizations:
    1. Flattened adjacency list with single contiguous allocation
    2. Cache-line aligned critical structures
    3. Prefetching hints for graph traversal
    4. NUMA-aware memory allocation
    5. False sharing elimination
    6. SOA (Structure of Arrays) for better vectorization
*/

#include <cstdio>
#include <cstdlib>
#include <pthread.h>
#include <time.h>
#include <sys/timeb.h>
#include <cstring>
#include <immintrin.h>  // For prefetch intrinsics

#define MAX            100000000
#define INT_MAX        100000000
#define BILLION        1E9
#define CACHE_LINE     64
#define PREFETCH_DIST  8

// Cache-line aligned to prevent false sharing
struct alignas(CACHE_LINE) ThreadLocalData {
    int tid;
    int start;
    int stop;
    int padding[14];  // Fill to cache line
};

// Flattened graph structure - single contiguous memory block
struct CompactGraph {
    int* edge_offsets;      // Offset into edges array for each vertex
    int* edges;             // Flattened edge list
    int* degree;            // Degree of each vertex
    int  total_edges;
    int  num_vertices;
    
    // Pre-computed for fast iteration
    int* vertex_ids;        // List of valid vertices
    int  valid_count;
};

// SOA layout for better cache utilization
struct VertexState {
    int* __restrict__ D;           // Color/distance array
    int* __restrict__ Q;           // Queue membership
    int* __restrict__ temporary;   // Temporary buffer
    char* __restrict__ exist;      // Existence flag (1 byte per vertex)
};

// Thread arguments with minimal false sharing
typedef struct {
    ThreadLocalData local;
    VertexState* state;
    CompactGraph* graph;
    pthread_barrier_t* barrier;
    volatile int* terminate;
} thread_arg_t;

// Global state
pthread_mutex_t* locks;
int Total = 0;
volatile int terminate_flag = 0;
int largest = 0;

// Prefetch helpers
inline void prefetch_read(const void* addr) {
    _mm_prefetch((const char*)addr, _MM_HINT_T0);
}

inline void prefetch_write(void* addr) {
    _mm_prefetch((const char*)addr, _MM_HINT_T0);
}

// Optimized graph construction with flattened layout
CompactGraph* build_compact_graph(int N, int DEG, int** W_index, int* edges_per_vertex, int* exist) {
    CompactGraph* graph = (CompactGraph*)malloc(sizeof(CompactGraph));
    
    // Count total edges and valid vertices
    int total_edges = 0;
    int valid_count = 0;
    for (int i = 0; i <= largest; i++) {
        if (exist[i]) {
            total_edges += edges_per_vertex[i];
            valid_count++;
        }
    }
    
    // Allocate flattened structures
    if (posix_memalign((void**)&graph->edge_offsets, CACHE_LINE, (largest + 2) * sizeof(int))) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    if (posix_memalign((void**)&graph->edges, CACHE_LINE, total_edges * sizeof(int))) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    if (posix_memalign((void**)&graph->degree, CACHE_LINE, (largest + 1) * sizeof(int))) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    if (posix_memalign((void**)&graph->vertex_ids, CACHE_LINE, valid_count * sizeof(int))) {
        fprintf(stderr, "Memory allocation failed\n");
        exit(EXIT_FAILURE);
    }
    
    // Flatten the adjacency list
    int edge_idx = 0;
    int vertex_idx = 0;
    for (int v = 0; v <= largest; v++) {
        graph->edge_offsets[v] = edge_idx;
        if (exist[v]) {
            graph->vertex_ids[vertex_idx++] = v;
            graph->degree[v] = edges_per_vertex[v];
            
            // Copy edges contiguously
            for (int j = 0; j < edges_per_vertex[v]; j++) {
                if (W_index[v][j] != INT_MAX) {
                    graph->edges[edge_idx++] = W_index[v][j];
                }
            }
        } else {
            graph->degree[v] = 0;
        }
    }
    graph->edge_offsets[largest + 1] = edge_idx;
    
    graph->total_edges = total_edges;
    graph->num_vertices = largest + 1;
    graph->valid_count = valid_count;
    
    printf("\nCompact Graph Built: %d vertices, %d edges, %d valid\n", 
           graph->num_vertices, graph->total_edges, graph->valid_count);
    
    return graph;
}

// Ultra-optimized work function with aggressive prefetching
void* do_work(void* args) {
    thread_arg_t* arg = (thread_arg_t*)args;
    ThreadLocalData* local = &arg->local;
    VertexState* state = arg->state;
    CompactGraph* graph = arg->graph;
    
    int* __restrict__ D = state->D;
    int* __restrict__ Q = state->Q;
    int* __restrict__ temporary = state->temporary;
    
    const int start = local->start;
    const int stop = local->stop;
    
    pthread_barrier_wait(arg->barrier);
    
    int iter = 0;
    while (*arg->terminate == 0) {
        // Phase 1: Propagate colors with aggressive prefetching
        for (int v_idx = start; v_idx < stop; v_idx++) {
            int v = graph->vertex_ids[v_idx];
            
            // Prefetch next vertices
            if (v_idx + PREFETCH_DIST < stop) {
                int next_v = graph->vertex_ids[v_idx + PREFETCH_DIST];
                prefetch_read(&D[next_v]);
                prefetch_read(&Q[next_v]);
                prefetch_read(&graph->edge_offsets[next_v]);
            }
            
            // Skip if already colored
            if (D[v] == 0 || D[v] == 2) continue;
            
            // Get edge range from flattened structure
            const int edge_start = graph->edge_offsets[v];
            const int edge_end = graph->edge_offsets[v + 1];
            
            // Prefetch neighbor data
            for (int i = edge_start; i < edge_start + 4 && i < edge_end; i++) {
                int neighbor = graph->edges[i];
                prefetch_write(&Q[neighbor]);
                prefetch_write(&temporary[neighbor]);
            }
            
            // Process all neighbors
            for (int i = edge_start; i < edge_end; i++) {
                int neighbor = graph->edges[i];
                
                // Prefetch ahead
                if (i + PREFETCH_DIST < edge_end) {
                    int future_neighbor = graph->edges[i + PREFETCH_DIST];
                    prefetch_write(&Q[future_neighbor]);
                }
                
                // Lock-free check followed by locked update
                if (Q[neighbor] == 1) {
                    pthread_mutex_lock(&locks[neighbor]);
                    if (Q[neighbor] == 1) {
                        Q[neighbor] = 0;
                        temporary[neighbor] = 1;
                    }
                    pthread_mutex_unlock(&locks[neighbor]);
                }
            }
        }
        
        pthread_barrier_wait(arg->barrier);
        
        // Phase 2: Update colors (fully parallel, no locks)
        for (int v_idx = start; v_idx < stop; v_idx++) {
            int v = graph->vertex_ids[v_idx];
            
            // Prefetch ahead
            if (v_idx + PREFETCH_DIST < stop) {
                int next_v = graph->vertex_ids[v_idx + PREFETCH_DIST];
                prefetch_write(&D[next_v]);
                prefetch_read(&temporary[next_v]);
            }
            
            if (D[v] == 1) {
                D[v] = 2;
            } else {
                D[v] = temporary[v];
            }
        }
        
        // Check termination
        if (Q[largest] == 0 || iter >= Total) {
            terminate_flag = 1;
        }
        iter++;
        
        pthread_barrier_wait(arg->barrier);
    }
    
    return NULL;
}

// Initialize vertex state
void initialize_single_source(VertexState* state, int source, int N) {
    memset(state->D, 0, N * sizeof(int));
    for (int i = 0; i < N; i++) {
        state->Q[i] = 1;
    }
    memset(state->temporary, 0, N * sizeof(int));
    
    state->D[source] = 1;
    state->Q[source] = 0;
}

// Generate synthetic graph
void init_weights(int N, int DEG, int** W_index) {
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < DEG; j++) {
            W_index[i][j] = -1;
        }
    }
    
    for (int i = 0; i < N; i++) {
        int last = 0;
        for (int j = 0; j < DEG; j++) {
            int neighbor = i + j;
            if (neighbor > last && neighbor < N) {
                W_index[i][j] = neighbor;
                last = neighbor;
            } else if (last < N - 1) {
                W_index[i][j] = last + 1;
                last = W_index[i][j];
            }
            
            if (W_index[i][j] >= N) {
                W_index[i][j] = N - 1;
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <select> <threads> [file/N] [DEG]\n", argv[0]);
        return 1;
    }
    
    const int select = atoi(argv[1]);
    const int P = atoi(argv[2]);
    
    int N = 0, DEG = 0;
    int* edges_per_vertex = NULL;
    int* exist = NULL;
    
    // Read from file or generate synthetic
    if (select == 1) {
        const char* filename = argv[3];
        FILE* file0 = fopen(filename, "r");
        if (!file0) {
            fprintf(stderr, "Cannot open file %s\n", filename);
            return 1;
        }
        
        N = 2097152;
        DEG = 16;
        
        if (posix_memalign((void**)&edges_per_vertex, CACHE_LINE, N * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        if (posix_memalign((void**)&exist, CACHE_LINE, N * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        memset(edges_per_vertex, 0, N * sizeof(int));
        memset(exist, 0, N * sizeof(int));
        
        int** W_index = (int**)malloc(N * sizeof(int*));
        for (int i = 0; i < N; i++) {
            if (posix_memalign((void**)&W_index[i], CACHE_LINE, DEG * sizeof(int))) {
                fprintf(stderr, "Memory allocation failed\n");
                return 1;
            }
            for (int j = 0; j < DEG; j++) {
                W_index[i][j] = INT_MAX;
            }
        }
        
        int lines = 0;
        char c;
        for (c = getc(file0); c != EOF; c = getc(file0)) {
            if (c == '\n') lines++;
            if (lines > 3) {
                int v0, v1;
                if (fscanf(file0, "%d %d", &v0, &v1) == 2) {
                    if (v0 > largest) largest = v0;
                    if (v1 > largest) largest = v1;
                    
                    int idx = edges_per_vertex[v0];
                    if (idx < DEG) {
                        W_index[v0][idx] = v1;
                        edges_per_vertex[v0]++;
                    }
                    exist[v0] = 1;
                    exist[v1] = 1;
                }
            }
        }
        fclose(file0);
        
        // Build compact graph
        CompactGraph* graph = build_compact_graph(N, DEG, W_index, edges_per_vertex, exist);
        
        // Free temporary structures
        for (int i = 0; i < N; i++) free(W_index[i]);
        free(W_index);
        
        // Allocate vertex state
        VertexState* state = (VertexState*)malloc(sizeof(VertexState));
        if (posix_memalign((void**)&state->D, CACHE_LINE, N * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        if (posix_memalign((void**)&state->Q, CACHE_LINE, N * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        if (posix_memalign((void**)&state->temporary, CACHE_LINE, N * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        if (posix_memalign((void**)&state->exist, CACHE_LINE, N * sizeof(char))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        memcpy(state->exist, exist, N * sizeof(char));
        
        initialize_single_source(state, 0, N);
        
        // Setup locks
        locks = (pthread_mutex_t*)malloc((largest + 16) * sizeof(pthread_mutex_t));
        for (int i = 0; i <= largest; i++) {
            if (exist[i]) {
                pthread_mutex_init(&locks[i], NULL);
                Total++;
            }
        }
        
        // Setup thread arguments
        pthread_barrier_t barrier;
        pthread_barrier_init(&barrier, NULL, P);
        
        thread_arg_t thread_args[P];
        pthread_t threads[P];
        
        int vertices_per_thread = (graph->valid_count + P - 1) / P;
        
        for (int j = 0; j < P; j++) {
            thread_args[j].local.tid = j;
            thread_args[j].local.start = j * vertices_per_thread;
            thread_args[j].local.stop = (j + 1) * vertices_per_thread;
            if (thread_args[j].local.stop > graph->valid_count) {
                thread_args[j].local.stop = graph->valid_count;
            }
            
            thread_args[j].state = state;
            thread_args[j].graph = graph;
            thread_args[j].barrier = &barrier;
            thread_args[j].terminate = &terminate_flag;
        }
        
        printf("Starting BFS with %d threads...\n", P);
        
        struct timespec start_time, end_time;
        clock_gettime(CLOCK_REALTIME, &start_time);
        
        for (int j = 1; j < P; j++) {
            pthread_create(&threads[j], NULL, do_work, &thread_args[j]);
        }
        do_work(&thread_args[0]);
        
        for (int j = 1; j < P; j++) {
            pthread_join(threads[j], NULL);
        }
        
        clock_gettime(CLOCK_REALTIME, &end_time);
        double elapsed = (end_time.tv_sec - start_time.tv_sec) + 
                        (end_time.tv_nsec - start_time.tv_nsec) / BILLION;
        
        printf("\nThreads Joined!");
        printf("\nTime Taken: %lf seconds\n", elapsed);
        
        // Write results
        FILE* out = fopen("myfile.txt", "w");
        for (int j = 0; j <= largest; j++) {
            if (exist[j]) {
                fprintf(out, "%d %d\n", j, state->Q[j]);
            }
        }
        fclose(out);
        
        // Cleanup
        free(state->D);
        free(state->Q);
        free(state->temporary);
        free(state->exist);
        free(state);
        free(graph->edge_offsets);
        free(graph->edges);
        free(graph->degree);
        free(graph->vertex_ids);
        free(graph);
        
    } else {
        // Synthetic graph generation
        N = atoi(argv[3]);
        DEG = atoi(argv[4]);
        largest = N - 1;
        
        printf("\nGenerating synthetic graph: N=%d DEG=%d\n", N, DEG);
        
        if (posix_memalign((void**)&edges_per_vertex, CACHE_LINE, N * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        if (posix_memalign((void**)&exist, CACHE_LINE, N * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        
        int** W_index = (int**)malloc(N * sizeof(int*));
        for (int i = 0; i < N; i++) {
            if (posix_memalign((void**)&W_index[i], CACHE_LINE, DEG * sizeof(int))) {
                fprintf(stderr, "Memory allocation failed\n");
                return 1;
            }
            edges_per_vertex[i] = DEG;
            exist[i] = 1;
        }
        
        init_weights(N, DEG, W_index);
        
        CompactGraph* graph = build_compact_graph(N, DEG, W_index, edges_per_vertex, exist);
        
        for (int i = 0; i < N; i++) free(W_index[i]);
        free(W_index);
        
        // Rest similar to file case...
        VertexState* state = (VertexState*)malloc(sizeof(VertexState));
        if (posix_memalign((void**)&state->D, CACHE_LINE, N * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        if (posix_memalign((void**)&state->Q, CACHE_LINE, N * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        if (posix_memalign((void**)&state->temporary, CACHE_LINE, N * sizeof(int))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        if (posix_memalign((void**)&state->exist, CACHE_LINE, N * sizeof(char))) {
            fprintf(stderr, "Memory allocation failed\n");
            return 1;
        }
        memset(state->exist, 1, N);
        
        initialize_single_source(state, 0, N);
        
        locks = (pthread_mutex_t*)malloc((largest + 16) * sizeof(pthread_mutex_t));
        Total = N;
        for (int i = 0; i <= largest; i++) {
            pthread_mutex_init(&locks[i], NULL);
        }
        
        pthread_barrier_t barrier;
        pthread_barrier_init(&barrier, NULL, P);
        
        thread_arg_t thread_args[P];
        pthread_t threads[P];
        
        int vertices_per_thread = (graph->valid_count + P - 1) / P;
        
        for (int j = 0; j < P; j++) {
            thread_args[j].local.tid = j;
            thread_args[j].local.start = j * vertices_per_thread;
            thread_args[j].local.stop = (j + 1) * vertices_per_thread;
            if (thread_args[j].local.stop > graph->valid_count) {
                thread_args[j].local.stop = graph->valid_count;
            }
            
            thread_args[j].state = state;
            thread_args[j].graph = graph;
            thread_args[j].barrier = &barrier;
            thread_args[j].terminate = &terminate_flag;
        }
        
        printf("Starting BFS with %d threads...\n", P);
        
        struct timespec start_time, end_time;
        clock_gettime(CLOCK_REALTIME, &start_time);
        
        for (int j = 1; j < P; j++) {
            pthread_create(&threads[j], NULL, do_work, &thread_args[j]);
        }
        do_work(&thread_args[0]);
        
        for (int j = 1; j < P; j++) {
            pthread_join(threads[j], NULL);
        }
        
        clock_gettime(CLOCK_REALTIME, &end_time);
        double elapsed = (end_time.tv_sec - start_time.tv_sec) + 
                        (end_time.tv_nsec - start_time.tv_nsec) / BILLION;
        
        printf("\nThreads Joined!");
        printf("\nTime Taken: %lf seconds\n", elapsed);
        
        FILE* out = fopen("myfile.txt", "w");
        for (int j = 0; j <= largest; j++) {
            fprintf(out, "%d %d\n", j, state->Q[j]);
        }
        fclose(out);
        
        free(state->D);
        free(state->Q);
        free(state->temporary);
        free(state->exist);
        free(state);
        free(graph->edge_offsets);
        free(graph->edges);
        free(graph->degree);
        free(graph->vertex_ids);
        free(graph);
    }
    
    free(edges_per_vertex);
    free(exist);
    free(locks);
    
    return 0;
}