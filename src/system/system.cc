#include "system.h"

#include "system/buffer_manager.h"
#include "system/file_manager.h"
#include "system/path_manager.h"
#include "system/string_manager.h"
#include "system/tmp_manager.h"
#include "system/tensor_manager.h"

System::System(
    const std::string& db_folder,
    uint64_t str_static_size,
    uint64_t str_dynamic_size,
    uint64_t shared_buffer_size,
    uint64_t private_buffer_size,
    uint64_t tensor_static_size,
    uint64_t tensor_dynamic_size,
    uint64_t workers
)
{
    QueryContext::set_query_ctx(&qc);

    FileManager::init(db_folder);
    BufferManager::init(shared_buffer_size, private_buffer_size, workers);
    PathManager::init(workers);
    StringManager::init(str_static_size, str_dynamic_size);
    TensorManager::init(tensor_static_size, tensor_dynamic_size);
    TmpManager::init(workers);
}

System::~System()
{
    tmp_manager.~TmpManager();
    tensor_manager.~TensorManager();
    string_manager.~StringManager();
    path_manager.~PathManager();
    buffer_manager.~BufferManager();
    file_manager.~FileManager();

    // The context the constructor installed goes with this object. A thread
    // left pointing at it would read a destroyed object the next time it
    // asks for its query context, as a later test in the same process does.
    if (QueryContext::_query_ctx == &qc) {
        QueryContext::set_query_ctx(nullptr);
    }
}
