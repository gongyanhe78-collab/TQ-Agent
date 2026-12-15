<template>
  <el-dialog
    :model-value="visible"
    title="长期记忆管理"
    width="560px"
    :close-on-click-modal="false"
    @update:model-value="$emit('close')"
    @open="loadMemories"
  >
    <div class="memory-hint">
      记忆用于跨会话记住你的偏好、关注区域与分析习惯；候选记忆需确认后才会被后续问答引用。
    </div>

    <div v-if="loading" class="memory-loading">正在加载记忆…</div>
    <div v-else-if="memories.length === 0" class="memory-empty">
      还没有任何长期记忆。对系统说「以后重点关注暴雨」之类的话即可自动提取。
    </div>

    <ul v-else class="memory-list">
      <li v-for="memory in memories" :key="memory.memory_id" class="memory-item">
        <div class="memory-main">
          <div class="memory-content">
            <el-tag size="small" type="warning" class="memory-category-tag">
              {{ categoryLabel(memory) }}
            </el-tag>
            <span class="memory-text" :title="displayText(memory)">{{ displayText(memory) }}</span>
          </div>
          <div
            v-if="memory.summary && memory.summary !== displayValue(memory)"
            class="memory-summary"
          >
            {{ memory.summary }}
          </div>
          <div class="memory-meta">
            <el-tag size="small" :type="memory.status === 'active' ? 'success' : 'info'">
              {{ memory.status === "active" ? "已生效" : "候选" }}
            </el-tag>
            <el-tag size="small" type="info">
              {{ memory.extraction_mode === "legacy" ? "旧数据" : "结构化" }}
            </el-tag>
            <span class="memory-confidence">置信度 {{ Math.round((memory.confidence || 0) * 100) }}%</span>
            <span v-if="memory.updated_at" class="memory-time">{{ formatTime(memory.updated_at) }}</span>
          </div>
        </div>
        <div class="memory-actions">
          <el-button
            v-if="memory.status !== 'active'"
            size="small"
            type="primary"
            plain
            @click="handleActivate(memory)"
          >
            确认
          </el-button>
          <el-button size="small" type="danger" plain @click="handleDelete(memory)">
            删除
          </el-button>
        </div>
      </li>
    </ul>
  </el-dialog>
</template>

<script setup>
import { ref } from "vue";
import { ElMessage, ElMessageBox } from "element-plus";
import { deleteMemory, getApiErrorMessage, listMemories, updateMemory } from "../api";

const props = defineProps({
  visible: { type: Boolean, default: false },
});
const emit = defineEmits(["close"]);

const memories = ref([]);
const loading = ref(false);

// 画像类别展示名（结构化 category → 中文；legacy 用 memory_type 兜底）。
const categoryLabels = {
  preference: "偏好",
  region: "关注区域",
  disaster: "关注灾种",
  habit: "分析习惯",
  style: "风格",
  identity: "身份",
  other: "其他",
};

// 分类标签：结构化行用 category，旧数据行用 memory_type。
const categoryLabel = (memory) => {
  const category = memory.category || memory.memory_type;
  return categoryLabels[category] || category || "偏好";
};

// 主文本：结构化行渲染「key：value」，旧数据行直接展示内容。
const displayText = (memory) => {
  if (memory.field_key && memory.field_value) {
    return `${memory.field_key}：${memory.field_value}`;
  }
  return memory.content || "";
};

// 取值文本（摘要对比用）：结构化行取 field_value，旧数据行取 content。
const displayValue = (memory) => memory.field_value || memory.content || "";

// 时间展示：ISO 字符串转本地时间。
const formatTime = (value) => {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString("zh-CN");
};

const loadMemories = async () => {
  if (!props.visible) return;
  loading.value = true;
  try {
    const data = await listMemories();
    memories.value = data.memories || [];
  } catch (error) {
    ElMessage.error(`加载记忆失败：${getApiErrorMessage(error)}`);
  } finally {
    loading.value = false;
  }
};

const handleActivate = async (memory) => {
  try {
    const result = await updateMemory(memory.memory_id, { status: "active" });
    const updated = result.memory || {};
    const index = memories.value.findIndex((item) => item.memory_id === memory.memory_id);
    if (index >= 0) memories.value[index] = { ...memories.value[index], ...updated, status: "active" };
    ElMessage.success("记忆已确认生效");
  } catch (error) {
    ElMessage.error(`确认失败：${getApiErrorMessage(error)}`);
  }
};

const handleDelete = async (memory) => {
  try {
    await ElMessageBox.confirm("确定删除这条记忆吗？删除后立即生效。", "删除记忆", {
      type: "warning",
      confirmButtonText: "删除",
      cancelButtonText: "取消",
    });
  } catch {
    return;
  }
  try {
    await deleteMemory(memory.memory_id);
    memories.value = memories.value.filter((item) => item.memory_id !== memory.memory_id);
    ElMessage.success("记忆已删除");
  } catch (error) {
    ElMessage.error(`删除失败：${getApiErrorMessage(error)}`);
  }
};
</script>

<style scoped>
.memory-hint {
  color: #85857f;
  font-size: 12px;
  line-height: 1.6;
  margin-bottom: 12px;
}
.memory-loading,
.memory-empty {
  color: #85857f;
  font-size: 13px;
  padding: 24px 0;
  text-align: center;
}
.memory-content {
  align-items: flex-start;
  display: flex;
  gap: 6px;
  line-height: 1.5;
}
.memory-category-tag {
  flex-shrink: 0;
}
.memory-text {
  word-break: break-all;
}
.memory-summary {
  color: #909399;
  font-size: 12px;
  line-height: 1.5;
  margin-top: 4px;
  padding-left: 2px;
}
.memory-time {
  color: #c0c4cc;
  font-size: 12px;
}
.memory-list {
  list-style: none;
  margin: 0;
  max-height: 420px;
  overflow-y: auto;
  padding: 0;
}
.memory-item {
  align-items: flex-start;
  border-bottom: 1px solid #efefea;
  display: flex;
  gap: 12px;
  justify-content: space-between;
  padding: 10px 4px;
}
.memory-item:last-child {
  border-bottom: none;
}
.memory-main {
  flex: 1;
  min-width: 0;
}
.memory-content {
  color: #3b3b38;
  font-size: 13px;
  line-height: 1.5;
  overflow-wrap: anywhere;
}
.memory-meta {
  align-items: center;
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}
.memory-confidence {
  color: #85857f;
  font-size: 12px;
}
.memory-actions {
  flex: 0 0 auto;
}
</style>
