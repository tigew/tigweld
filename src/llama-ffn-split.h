#pragma once

#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"

#include <array>
#include <functional>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// splits the neurons of the SwiGLU FFNs between the device of the layer and the CPU, which compute at the same time
// TIGWELD_FFN_CPU_MIB: the size of the weights that the device does not hold. All FFN weights must be in host memory (-ot "ffn_(gate|up|down)\.weight=CPU")
// TIGWELD_FFN_LEND=1: some of these weights are on the device too, in the memory of the free K/V cells
// TIGWELD_FFN_TAIL_MIB: up to this size of these weights is at the end of the compute buffer, which only the large batches need. They are copied again after such a batch
// TIGWELD_FFN_RING=1: some of these weights are copied to the device in each step, into two slots, while the CPU works
// TIGWELD_FFN_POOL=1: with LEND and RING, the parts of the device are in one piece of memory that ends with the pages of the free K/V cells, see ggml_backend_cuda_pages_i.
//   For each number of pages that the cells need there is a layout of its own. The weights move when a chat needs another one
// TIGWELD_FFN_LOAN_MIB: up to this size of these weights is in memory that the driver takes back when another program needs it, see ggml_backend_cuda_loan_i. The CPU has them then
// TIGWELD_TILES=2: the weights of the device and of the ring are in tiles, see ggml_backend_cuda_tiles_i. This needs the ring
// TIGWELD_DRAFT_FFN_CPU=<n>: the CPU has the last n neurons of each layer of a DFlash draft model, whose FFN weights must be in host memory too
class llama_ffn_split {
public:
    // memory of a K or V tensor: the first row bytes per cell are in use, the rest is free
    // row = 0: memory that only the large batches need: a part of the end of the compute buffer or of the layer inputs
    // loan: memory that the driver can take back
    struct region {
        ggml_tensor * tensor;
        size_t        row;
        bool          loan = false;
        size_t        offs = 0; // a slice of the tensor
        size_t        size = 0; // 0: all of it

        bool   is_tail() const { return row == 0 && !loan; }
        size_t nbytes () const { return size > 0 ? size : ggml_nbytes(tensor); }
    };

    // nullptr if it is off
    static std::unique_ptr<llama_ffn_split> create      (const llama_model & model);
    static std::unique_ptr<llama_ffn_split> create_draft(const llama_model & model);

    // true until lend is called: the weights are not loaded yet
    bool wants_regions() const { return !ready; }

    // of the K/V cells that lend gets later, nullptr: the usual one
    ggml_backend_buffer_type_t cells_buffer_type(ggml_backend_dev_t dev) const;

    // the owner calls use before the first n cells are used, and detach before the regions are freed
    // sync: called before the weights on the device change, the device must be done with all graphs, and they must be built again
    void lend  (const std::vector<region> & regions, std::function<void()> sync);
    void use   (uint32_t n, bool shrink);
    void detach();

    // memory of the device for another user until the next call of use, nullptr if there is none. Only with the pool, some weights go to the host for this time
    // size: how much is wanted, then how much it is
    void * lend_memory(ggml_backend_dev_t dev, size_t & size);

    // the device computes larger batches alone
    static int64_t max_cpu_tokens();

    // for a graph that is allocated and not computed yet, also of a context that shares the compute buffer
    // range: its part of the compute buffer, nullptr: another graph can have used all of it
    // n_tokens: 0 if the graph does not read the weights
    // all_outputs: it has an output for each token. The tail gets its place from such a small graph, the others need less room for the results
    // dirty: it writes to the other regions with row = 0
    // sync: called before the weights are copied
    // returns false if the graph cannot run because its results would be over the weights. There is more room for the next one
    bool has_tail() const { return any_tail; }
    bool use_tail(const ggml_gallocr_graph_range * range, int64_t n_tokens, bool all_outputs, bool dirty, const std::function<void()> & sync);
    // before the compute buffer can be allocated again
    void drop_tail();

    // the split of a draft model: the CPU runs its parts after the ones of the target, never at the same time. nullptr: on its own again
    void follow(llama_ffn_split * target);

    ggml_tensor * build(const llm_graph_context & g, ggml_tensor * cur, int il) const;

    // build() computes with this weight, without LoRA adapters
    bool has(const ggml_tensor * t) const;

private:
    // the neurons of a layer: dev | ring | extra.. | host
    struct part {
        ggml_tensor * gate = nullptr;
        ggml_tensor * up   = nullptr;
        ggml_tensor * down = nullptr;
    };
    // neurons in the memory of a region
    struct place {
        part    weights;
        region  reg   = {};
        size_t  start = 0; // of the weights in the region
        int64_t first = 0; // neuron
        int64_t n     = 0;
        int64_t max   = 0;
        bool    loan_here = false; // the device has enough of the region
        ggml_context_ptr ctx;
    };
    struct layer {
        part dev;
        part ring;  // in a slot of the ring
        part large; // for the batches that the device computes: all neurons after dev, in the slots of the ring
        part host;  // the same in the model file, if there is no ring
        const char * pinned[3] = {}; // of the neurons from first_pinned on
        std::unique_ptr<ggml_cpu_ffn, void (*)(ggml_cpu_ffn *)> cpu{ nullptr, ggml_cpu_ffn_free };
        std::array<place, 2> extra; // cells come last: the others stay when a chat grows
        int64_t n_dev  = 0;
        int64_t n_ring = 0;
        int64_t first_pinned = 0;
        int64_t first_cpu    = 0; // the CPU has the neurons from this one on
        size_t  step_bytes = 0; // of STEP neurons
        ggml_context_ptr ctx_ring;
        ggml_context_ptr ctx_large;
        ggml_context_ptr ctx_host;

        int64_t n_extra  () const { return extra[0].n   + extra[1].n; }
        int64_t max_extra() const { return extra[0].max + extra[1].max; }
    };

    llama_ffn_split(const llama_model & model, double target, bool draft);

    void load      (const std::vector<region> & regions);
    void load_draft(int64_t n_cpu);
    void load_parts(); // of the device and of the CPU, n_dev is set
    void init_tiles();
    static void set_order(const std::vector<llama_ffn_split *> & splits);
    void make     (part & p, ggml_context * ctx, int il, int64_t n, const char * suffix) const;
    // set: the rows of data are stride bytes apart, unit rows stay together
    void pack     (const part & p, int il, int64_t first, const std::function<void(ggml_tensor * t, const char * data, size_t stride)> & set) const;
    void copy_rows(void * dst, const ggml_tensor * t, const char * data, size_t stride) const;
    void upload   (const part & p, int il, int64_t first, int64_t n_here = 0) const; // the first n_here neurons are there
    void load_ring();
    void load_pool(const std::vector<region> & cells);
    size_t pool_size(int id) const;
    int  find_level(uint32_t n_used) const;
    void set_level(int id);
    void place_dev(int id);
    std::vector<region> make_loan(size_t size);
    void look_at_loan();
    void set_extra(int il, const std::array<int64_t, 2> & n);
    bool in_tail   (const place & x) const;
    void limit_tail(const ggml_gallocr_graph_range & range, int64_t n_tokens);
    void place_tail(const ggml_gallocr_graph_range & range);

    const llama_model & model;
    const double target;
    const bool   draft;
    llama_ffn_split * before = nullptr; // the one that this one follows
    int64_t n_ff = 0;
    bool ready = false;

    std::function<void()> sync;
    std::unique_ptr<ggml_cpu_ffn_work, void (*)(ggml_cpu_ffn_work *)> work{ nullptr, ggml_cpu_ffn_work_free };
    std::vector<layer> layers;
    std::vector<ggml_context_ptr> ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    // neurons per layer
    struct level {
        std::vector<int64_t> dev; // only different with the pool
        std::vector<int64_t> ring;
    };
    std::vector<level> levels; // the first one is for a short chat, the last one for one that needs all cells
    int      level_id = -1;
    uint32_t n_cells  = 0;

    const ggml_backend_cuda_pages_i * pages = nullptr;
    ggml_context_ptr      ctx_pool;
    ggml_backend_buffer_t buf_pool = nullptr;
    ggml_tensor *         pool     = nullptr; // all of it: memory of its own, then the pages of the cells, the last cells first
    size_t  pool_own   = 0;
    size_t  pool_group = 0; // the pages that all K and V tensors need for the same cells
    size_t  pool_lent  = 0; // bytes after the device parts that another user has, see lend_memory
    int64_t pool_row   = 0; // bytes per cell of a tensor

    ggml_context_ptr    ctx_tail;
    std::vector<region> tail;
    bool     any_tail    = false; // there are regions that the large batches need
    size_t   tail_size   = 0;     // of the part in the compute buffer
    uint64_t tail_gen    = 0;
    char *   tail_base   = nullptr; // nullptr until the compute buffer is known
    bool     tail_dirty  = false;
    int64_t  n_tail_load = 0;
    int64_t  n_tail_wait = 0;     // small graphs before the tail was placed
    int64_t  n_tail_hit  = 0;     // steps in a row with another graph in this memory

    const ggml_backend_cuda_loan_i * loan = nullptr;
    int64_t t_loan_look  = 0; // of the last look at the loan
    int64_t t_loan_back  = 0; // when the last part came back
    int64_t t_loan_wait  = 1000*1000; // from then on until the next part may come back
    int64_t n_loan_steps = 0; // since the last part came back
    bool    loan_judge   = false; // not known yet if it stays long enough

    size_t   slot    = 0;
    ggml_backend_buffer_t buf_ring = nullptr;
    ggml_backend_buffer_t buf_host = nullptr;
    const ggml_backend_cuda_ring_i  * iface = nullptr;
    const ggml_backend_cuda_tiles_i * tiles = nullptr;
    int64_t unit = 1; // rows of a tile, only the model file has them one by one
    std::unique_ptr<ggml_backend_cuda_ring, void (*)(ggml_backend_cuda_ring *)> ring{ nullptr, nullptr };
};
