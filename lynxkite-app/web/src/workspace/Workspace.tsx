// The LynxKite workspace editor.

import {
  Background,
  BackgroundVariant,
  type Connection,
  MarkerType,
  type Node,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type XYPosition,
} from "@xyflow/react";
import axios from "axios";
import {
  lazy,
  type MouseEvent,
  memo,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { Link } from "react-router";
import useSWR, { type Fetcher } from "swr";
import type { Array as YArray, Map as YMap } from "yjs";
import ArrowBackUp from "~icons/tabler/arrow-back-up.jsx";
import ArrowForwardUp from "~icons/tabler/arrow-forward-up.jsx";
import Arrow from "~icons/tabler/arrow-wave-right-up.jsx";
import Backspace from "~icons/tabler/backspace.jsx";
import ChevronsRight from "~icons/tabler/chevrons-right.jsx";
import GridDots from "~icons/tabler/grid-dots.jsx";
import Apps from "~icons/tabler/layout-grid-add.jsx";
import SidebarExpand from "~icons/tabler/layout-sidebar-right-expand.jsx";
import LibraryMinus from "~icons/tabler/library-minus.jsx";
import LibraryPlus from "~icons/tabler/library-plus.jsx";
import Pause from "~icons/tabler/player-pause.jsx";
import Play from "~icons/tabler/player-play.jsx";
import Robot from "~icons/tabler/robot.jsx";
import RotateClockwise from "~icons/tabler/rotate-clockwise.jsx";
import Settings from "~icons/tabler/settings.jsx";
import Transfer from "~icons/tabler/transfer.jsx";
import Close from "~icons/tabler/x.jsx";
import type { Op as OpsOp, WorkspaceEdge, WorkspaceNode } from "../apiTypes.ts";
import favicon from "../assets/favicon.ico";
import {
  apiJson,
  getConfig,
  isStaticWorkspaceMode,
  parentPath,
  uploadFile,
  useFolderPermissions,
  usePath,
} from "../common.ts";
import Tooltip from "../Tooltip.tsx";
import UserMenu from "../UserMenu";
import { useAutoConnect } from "./autoConnect.ts";
import { copySelection, cutSelection, pasteSelection } from "./clipboard.ts";
import { type CRDTWorkspace, nodeToYMap, useCRDTWorkspace } from "./crdt.ts";
import EnvironmentSelector from "./EnvironmentSelector";
import ExecutionOptions from "./ExecutionOptions.tsx";
import { GRID_SIZE, snapChangesToGrid } from "./grid.ts";
import LynxKiteEdge from "./LynxKiteEdge.tsx";
import { LynxKiteNodeState, LynxKiteState } from "./LynxKiteState";
import {
  BOX_DRAG_MIME,
  buildCategoryHierarchy,
  type Catalogs,
  NodeSearchInternal,
} from "./NodeSearch.tsx";
import NodeWithGraphCreationView from "./nodes/GraphCreationNode.tsx";
import Group from "./nodes/Group.tsx";
import NodeWithComment from "./nodes/NodeWithComment.tsx";
import NodeWithGradio from "./nodes/NodeWithGradio.tsx";
import NodeWithGraphVisualization from "./nodes/NodeWithGraphVisualization.tsx";
import NodeWithImage from "./nodes/NodeWithImage.tsx";
import NodeWithMolecule from "./nodes/NodeWithMolecule.tsx";
import NodeWithParams from "./nodes/NodeWithParams";
import NodeWithTableView from "./nodes/NodeWithTableView.tsx";
import NodeWithVisualization from "./nodes/NodeWithVisualization.tsx";
import { useStaticWorkspace } from "./staticWorkspace.ts";
import { WorkspaceProgress } from "./WorkspaceProgress.tsx";

const Assistant = lazy(() => import("./Assistant.tsx"));

// The workspace gets re-rendered on every frame when a node is moved.
// Surprisingly, re-rendering the icons is very expensive in dev mode.
// Memoizing them fixes it.
const DeleteIcon = memo(Backspace);
const UndoIcon = memo(ArrowBackUp);
const RedoIcon = memo(ArrowForwardUp);
const GridIcon = memo(GridDots);
const GridOffIcon = memo(Arrow);
const GroupIcon = memo(LibraryPlus);
const UngroupIcon = memo(LibraryMinus);
const RestartIcon = memo(RotateClockwise);
const RobotIcon = memo(Robot);
const PlayIcon = memo(Play);
const PauseIcon = memo(Pause);
const ChangeTypeIcon = memo(Transfer);
const BoxesIcon = memo(Apps);
const SettingsIcon = memo(Settings);
const BarExpandIcon = memo(SidebarExpand);
const BarCollapseIcon = memo(ChevronsRight);

type SidePanel = "boxes" | "assistant" | "others";

export default function Workspace(props: any) {
  return (
    <ReactFlowProvider>
      <LynxKiteFlow {...props} />
    </ReactFlowProvider>
  );
}

const ICONIZE_THRESHOLD = 0.3;
const NON_ICONIZED_NODE_TYPES = new Set([
  "visualization",
  "graph_visualization",
  "image",
  "molecule",
]);

function LynxKiteFlow() {
  const reactFlow = useReactFlow();
  const reactFlowContainer = useRef<HTMLDivElement>(null);
  const cursorScreenPos = useRef<XYPosition | null>(null);
  const selectedNodeIdsRef = useRef<Set<string>>(new Set());
  const selectedEdgeIdsRef = useRef<Set<string>>(new Set());
  const [isShiftPressed, setIsShiftPressed] = useState(false);
  const [isAreaSelecting, setIsAreaSelecting] = useState(false);
  const [activePanel, setActivePanel] = useState<SidePanel>("others");
  const [barOpen, setBarOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [searchFocusKey, setSearchFocusKey] = useState(0);
  const [gridSnapEnabled, setGridSnapEnabled] = useState(
    () => localStorage.getItem("gridSnapEnabled") === "true",
  );
  const isStatic = isStaticWorkspaceMode();
  const path = usePath().replace(/^[/]edit[/]/, "");
  const [message, setMessage] = useState(null as string | null);
  const [iconized, setIconized] = useState(reactFlow.getZoom() < ICONIZE_THRESHOLD);
  const permissions = useFolderPermissions(path);
  const canWrite = isStatic ? false : permissions.write;
  // Users without write access only get the assistant, which works in Ask mode for them.
  const panel: SidePanel = canWrite ? activePanel : "assistant";
  // Conditional useFoo hooks are safe here because isStatic never changes.
  // biome-ignore-start lint/correctness/useHookAtTopLevel: isStatic is static
  const crdt: CRDTWorkspace = isStatic
    ? useStaticWorkspace()
    : useCRDTWorkspace(path, canWrite, !isStatic);
  // biome-ignore-end lint/correctness/useHookAtTopLevel: isStatic is static
  const workspace = crdt.ws;
  const workspaceReady = Boolean(workspace) && (isStatic || !permissions.isLoading);
  const shortPath = (isStatic ? (workspace?.path ?? "workspace.lynxkite") : path)!
    .split("/")
    .pop()!
    .replace(/[.]lynxkite([.]json)?$/, "");
  const nodes = crdt.feNodes;
  const edges = crdt.feEdges;
  const selectedNodeCount = crdt.selectedNodeCount;
  const isAnyGroupSelected = crdt.isAnyGroupSelected;
  const nodesRef = useRef(nodes);
  const onNodesChangeRef = useRef(crdt?.onFENodesChange);
  useEffect(() => {
    nodesRef.current = nodes;
    onNodesChangeRef.current = crdt?.onFENodesChange;
  }, [nodes, crdt?.onFENodesChange]);
  const autoConnect = useAutoConnect(edges, crdt);
  const workspaceContextValue = useMemo(
    () => ({ workspace: workspace as any, canWrite }),
    [workspace, canWrite],
  );
  const nodeStateContextValue = useMemo(() => ({ iconized }), [iconized]);

  useEffect(() => {
    selectedNodeIdsRef.current = new Set(nodes.filter((n) => n.selected).map((n) => n.id));
    selectedEdgeIdsRef.current = new Set(edges.filter((e) => e.selected).map((e) => e.id));
  }, [nodes, edges]);

  // Track Shift key state
  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent): void {
      if (event.key === "Shift") {
        setIsShiftPressed(true);
      }
    }

    function handleKeyUp(event: KeyboardEvent): void {
      if (event.key === "Shift") {
        setIsShiftPressed(false);
      }
    }

    document.addEventListener("keydown", handleKeyDown);
    document.addEventListener("keyup", handleKeyUp);

    return () => {
      document.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("keyup", handleKeyUp);
    };
  }, []);

  useEffect(() => {
    localStorage.setItem("gridSnapEnabled", String(gridSnapEnabled));
  }, [gridSnapEnabled]);

  const fetcher: Fetcher = (resource: string, init?: RequestInit) => apiJson(resource, init);
  const encodedPathForAPI = path!
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/");
  const catalog = useSWR<Catalogs>(
    isStatic ? null : `/api/catalog?workspace=${encodedPathForAPI}`,
    fetcher as Fetcher<Catalogs>,
  );
  const config = getConfig();
  // Workspaces may have no environment set yet. Fall back to the first available one.
  const currentEnv = crdt?.ws?.env || (catalog.data ? Object.keys(catalog.data)[0] : "") || "";
  useEffect(() => {
    // Persist the fallback so the backend runs the workspace in the same environment.
    if (canWrite && crdt?.ws && !crdt.ws.env && currentEnv) crdt.setEnv(currentEnv);
  }, [canWrite, crdt, currentEnv]);
  const categoryHierarchy = useMemo(
    () =>
      catalog.data && currentEnv ? buildCategoryHierarchy(catalog.data[currentEnv] ?? {}) : null,
    [catalog.data, currentEnv],
  );
  const nodeTypes = useMemo(
    () => ({
      basic: NodeWithParams,
      visualization: NodeWithVisualization,
      graph_visualization: NodeWithGraphVisualization,
      image: NodeWithImage,
      table_view: NodeWithTableView,
      service: NodeWithTableView,
      gradio: NodeWithGradio,
      graph_creation_view: NodeWithGraphCreationView,
      molecule: NodeWithMolecule,
      comment: NodeWithComment,
      node_group: Group,
    }),
    [],
  );
  const edgeTypes = useMemo(
    () => ({
      default: LynxKiteEdge,
    }),
    [],
  );
  const defaultEdgeOptions = useMemo(
    () => ({
      markerEnd: {
        type: MarkerType.ArrowClosed,
        color: "#888",
        width: 15,
        height: 15,
      },
    }),
    [],
  );
  const fitViewOptions = useMemo(() => ({ maxZoom: 1 }), []);
  const onNodesChange = useCallback(
    (changes: any[]) => {
      const snapped = snapChangesToGrid(
        changes,
        isShiftPressed || gridSnapEnabled,
        nodesRef.current,
      );
      onNodesChangeRef.current?.(snapped);
    },
    [isShiftPressed, gridSnapEnabled],
  );
  const onMove = useCallback(() => {
    const nextIconized = reactFlow.getZoom() < ICONIZE_THRESHOLD;
    setIconized((prev) => (prev === nextIconized ? prev : nextIconized));
  }, [reactFlow]);

  function clearSelection() {
    if (!crdt) return;
    const selectedNodes = nodes.filter((n) => n.selected);
    const selectedEdges = edges.filter((e) => e.selected);
    if (selectedNodes.length > 0) {
      crdt.onFENodesChange?.(
        selectedNodes.map((n) => ({
          id: n.id,
          type: "select" as const,
          selected: false,
        })),
      );
    }
    if (selectedEdges.length > 0) {
      crdt.onFEEdgesChange?.(
        selectedEdges.map((e) => ({
          id: e.id,
          type: "select" as const,
          selected: false,
        })),
      );
    }
  }

  // Global keyboard shortcuts.
  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      const isPrimaryModifierPressed = event.ctrlKey || event.metaKey;
      // Open the box panel and focus its search on "/".
      if (isTypingInFormElement()) return;
      if (event.key === "/" && categoryHierarchy && canWrite) {
        event.preventDefault();
        setBarOpen(true);
        setActivePanel("boxes");
        setSearchFocusKey((k) => k + 1);
      } else if (event.key === "Escape") {
        event.preventDefault();
        clearSelection();
      } else if (event.key === "r" && canWrite) {
        event.preventDefault();
        executeWorkspace();
      } else if (isPrimaryModifierPressed) {
        if (event.key === "z" && canWrite) {
          crdt?.undo();
        } else if (event.key === "y" && canWrite) {
          crdt?.redo();
        } else {
          const key = event.key.toLowerCase();
          if (key === "c") {
            const selection = window.getSelection();
            if (selection && !selection.isCollapsed) {
              return;
            }
            copySelection(nodes, edges, crdt?.ws ?? {});
          } else if (key === "v" && canWrite) {
            pasteSelection(crdt, cursorScreenPos, reactFlow, setMessage);
          } else if (key === "x" && canWrite) {
            cutSelection(nodes, edges, crdt?.ws ?? {}, deleteSelection);
          } else if (key === "a") {
            event.preventDefault();
            selectAll();
          }
        }
      }
    };
    document.addEventListener("keyup", handleKey);
    return () => {
      document.removeEventListener("keyup", handleKey);
    };
  }, [categoryHierarchy, canWrite, crdt, nodes, edges]);

  function getBestPosition() {
    const W = reactFlowContainer.current!.clientWidth;
    const H = reactFlowContainer.current!.clientHeight;
    const w = 200;
    const h = 200;
    const SPEED = 20;
    const GAP = 50;
    const pos = { x: 100, y: 100 };
    while (pos.y < H) {
      // Find a position that is not occupied by a node.
      const fpos = reactFlow.screenToFlowPosition(pos);
      const occupied = nodes.some((n) => {
        const np = n.position;
        return (
          np.x < fpos.x + w + GAP &&
          np.x + (n.width ?? 0) + GAP > fpos.x &&
          np.y < fpos.y + h + GAP &&
          np.y + (n.height ?? 0) + GAP > fpos.y
        );
      });
      if (!occupied) {
        return pos;
      }
      // Move the position to the right and down until we find a free spot.
      pos.x += SPEED;
      if (pos.x + w > W) {
        pos.x = 100;
        pos.y += SPEED;
      }
    }
    return { x: 100, y: 100 };
  }

  function isTypingInFormElement() {
    const activeElement = document.activeElement;
    return (
      activeElement &&
      (activeElement.tagName === "INPUT" ||
        activeElement.tagName === "TEXTAREA" ||
        (activeElement as HTMLElement).isContentEditable)
    );
  }

  function findFreeId(prefix: string) {
    let i = 1;
    let id = `${prefix} ${i}`;
    const used = new Set(nodes.map((n) => n.id));
    while (used.has(id)) {
      i += 1;
      id = `${prefix} ${i}`;
    }
    return id;
  }
  function addNode(node: Partial<WorkspaceNode>) {
    crdt?.addNode(node);
  }
  function nodeFromMeta(meta: OpsOp): Partial<WorkspaceNode> {
    const node: Partial<WorkspaceNode> = {
      type: meta.type,
      width: GRID_SIZE * 9,
      height: GRID_SIZE * 9,
      data: {
        meta: meta,
        title: meta.name,
        op_id: meta.id || meta.name,
        params: Object.fromEntries(meta.params.map((p) => [p.name, p.default])),
      },
    };
    return node;
  }
  // Adds a box from the box panel. Without a position it goes to a free spot on the screen.
  function addNodeFromPanel(meta: OpsOp, screenPos?: XYPosition) {
    const node = nodeFromMeta(meta);
    node.position = reactFlow.screenToFlowPosition(screenPos ?? getBestPosition());
    node.id = findFreeId(node.data!.title);
    addNode(node);
  }

  const onConnect = useCallback(
    (connection: Connection) => {
      if (
        !connection.source ||
        !connection.target ||
        !connection.sourceHandle ||
        !connection.targetHandle
      ) {
        return;
      }
      const edge: WorkspaceEdge = {
        id: `${connection.source} ${connection.sourceHandle} ${connection.target} ${connection.targetHandle}`,
        source: connection.source,
        sourceHandle: connection.sourceHandle,
        target: connection.target,
        targetHandle: connection.targetHandle,
      };
      const sourceNode = nodes.find((n) => n.id === edge.source);
      const targetNode = nodes.find((n) => n.id === edge.target);
      const prevInput = (targetNode?.data as any)?.input_metadata ?? [];
      if (edge.sourceHandle === "output" && targetNode && prevInput.length <= 1) {
        // only if the source is single output and the target is single input or missing
        const nextInputMetadata = (sourceNode?.data as any)?.output_metadata ?? null;
        crdt?.applyChange((conn) => {
          const wnodes = conn.ws.get("nodes") as YArray<any>;
          const wnode = wnodes.toArray().find((n) => (n as YMap<any>).get("id") === targetNode.id);
          const target_data = (wnode as YMap<any>)?.get("data") as YMap<any>;
          if (target_data?.get("input_metadata") !== nextInputMetadata) {
            target_data?.set("input_metadata", nextInputMetadata);
          }
        });
      }
      crdt?.addEdge(edge);
    },
    [crdt, nodes],
  );
  const zoomToReadableNode = useCallback(
    (event: MouseEvent, node: Node) => {
      if (!iconized || node.data?.collapsed || NON_ICONIZED_NODE_TYPES.has(node.type || "")) return;
      // Area selection drag should not trigger auto-zoom.
      if (isAreaSelecting) return;
      if ((event.target as Element).closest(".react-flow__resize-control")) return;

      const selectedNodeIdsBeforeClick = new Set(selectedNodeIdsRef.current);
      const selectedEdgeIdsBeforeClick = new Set(selectedEdgeIdsRef.current);
      const shouldPreserveSelection = selectedNodeIdsBeforeClick.has(node.id);

      // React Flow may collapse a multi-selection to a single node on click.
      // Restore the previous selection if the click happened inside the selected area.
      if (shouldPreserveSelection && crdt) {
        requestAnimationFrame(() => {
          crdt.onFENodesChange?.(
            nodes.map((n) => ({
              id: n.id,
              type: "select" as const,
              selected: selectedNodeIdsBeforeClick.has(n.id),
            })),
          );
          crdt.onFEEdgesChange?.(
            edges.map((e) => ({
              id: e.id,
              type: "select" as const,
              selected: selectedEdgeIdsBeforeClick.has(e.id),
            })),
          );
        });
      }

      reactFlow.fitView({
        nodes: [node],
        duration: 500,
        maxZoom: 0.85,
        padding: 0.7,
      });
    },
    [iconized, isAreaSelecting, reactFlow, crdt, nodes, edges],
  );
  const parentDir = parentPath(path!);
  const parentDirUrl = `/dir/${parentDir
    .split("/")
    .map((segment) => encodeURIComponent(segment))
    .join("/")}`;
  function onDragOver(e: React.DragEvent<HTMLDivElement>) {
    e.stopPropagation();
    e.preventDefault();
  }
  function onMouseMove(e: React.MouseEvent<HTMLDivElement>) {
    cursorScreenPos.current = { x: e.clientX, y: e.clientY };
  }
  async function onDrop(e: React.DragEvent<HTMLDivElement>) {
    e.stopPropagation();
    e.preventDefault();
    if (!canWrite) return;
    if (!catalog.data || !currentEnv) {
      return;
    }
    const boxId = e.dataTransfer.getData(BOX_DRAG_MIME);
    if (boxId) {
      const meta = Object.values(catalog.data[currentEnv] ?? {}).find(
        (op) => (op.id || op.name) === boxId,
      );
      if (meta) addNodeFromPanel(meta, { x: e.clientX, y: e.clientY });
      return;
    }
    const file = e.dataTransfer.files[0];
    if (!file) return;
    try {
      await uploadFile(file, {
        onProgress: (uploadedBytes, totalBytes) => {
          const percentCompleted = totalBytes
            ? Math.round((100 * uploadedBytes) / totalBytes)
            : 100;
          if (percentCompleted === 100) setMessage("Processing file...");
          else setMessage(`Uploading ${percentCompleted}%`);
        },
      });
      setMessage(null);
      const cat = catalog.data[currentEnv];
      const node = nodeFromMeta(cat["Import file"]);
      node.id = findFreeId(node.data!.title);
      node.position = reactFlow.screenToFlowPosition({
        x: e.clientX,
        y: e.clientY,
      });
      node.data!.params.file_path = `uploads/${file.name}`;
      if (file.name.includes(".csv")) {
        node.data!.params.file_format = "csv";
      } else if (file.name.includes(".parquet")) {
        node.data!.params.file_format = "parquet";
      } else if (file.name.includes(".json")) {
        node.data!.params.file_format = "json";
      } else if (file.name.includes(".xls")) {
        node.data!.params.file_format = "excel";
      } else if (file.name.includes(".cif")) {
        node.data!.params.file_format = "cif";
      } else if (file.name.includes(".pdb")) {
        node.data!.params.file_format = "pdb";
      }
      addNode(node);
    } catch (error) {
      setMessage("File upload failed.");
      console.error("File upload failed.", error);
    }
  }
  async function executeWorkspace() {
    const response = await axios.post(`/api/execute_workspace?name=${encodeURIComponent(path)}`);
    if (response.status !== 200) {
      setMessage("Workspace execution failed.");
    }
  }
  const selectAll = useCallback(() => {
    if (crdt?.onFENodesChange) {
      crdt.onFENodesChange(nodes.map((n) => ({ id: n.id, type: "select", selected: true })));
    }
    if (crdt?.onFEEdgesChange) {
      crdt.onFEEdgesChange(edges.map((e) => ({ id: e.id, type: "select", selected: true })));
    }
  }, [crdt, nodes, edges]);
  function deleteSelection() {
    const selectedNodeIds = new Set(nodes.filter((n) => n.selected).map((n) => n.id));
    const edgesToRemoveIds = new Set(
      edges
        .filter(
          (edge) =>
            edge.selected || selectedNodeIds.has(edge.source) || selectedNodeIds.has(edge.target),
        )
        .map((e) => e.id),
    );
    if (selectedNodeIds.size === 0 && edgesToRemoveIds.size === 0) {
      return;
    }
    crdt?.applyChange((conn) => {
      const wnodes = conn.ws.get("nodes") as YArray<any>;
      const nodeIndices: number[] = [];
      let nodeIdx = 0;
      for (const node of wnodes) {
        if (selectedNodeIds.has((node as YMap<any>).get("id") as string)) {
          nodeIndices.push(nodeIdx);
        }
        nodeIdx += 1;
      }
      for (const idx of nodeIndices.sort((a, b) => b - a)) {
        wnodes.delete(idx);
      }
      const wedges = conn.ws.get("edges") as YArray<any>;
      const edgeIndices: number[] = [];
      let edgeIdx = 0;
      for (const edge of wedges) {
        if (edgesToRemoveIds.has((edge as YMap<any>).get("id") as string)) {
          edgeIndices.push(edgeIdx);
        }
        edgeIdx += 1;
      }
      for (const idx of edgeIndices.sort((a, b) => b - a)) {
        wedges.delete(idx);
      }
    });
  }
  function changeBox() {
    const [selectedNode] = nodes.filter((n) => n.selected);
    reactFlow.updateNodeData(selectedNode.id, { op_id: "" });
  }
  function groupSelection() {
    const selectedNodes = nodes.filter((n) => n.selected && !n.parentId);
    const groupNode = {
      id: findFreeId("Group"),
      type: "node_group",
      position: { x: 0, y: 0 },
      width: 0,
      height: 0,
      data: { title: "Group", params: {} },
    };
    let top = Number.POSITIVE_INFINITY;
    let left = Number.POSITIVE_INFINITY;
    let bottom = Number.NEGATIVE_INFINITY;
    let right = Number.NEGATIVE_INFINITY;
    const PAD = 50;
    for (const node of selectedNodes) {
      if (node.position.y - PAD < top) top = node.position.y - PAD;
      if (node.position.x - PAD < left) left = node.position.x - PAD;
      if (node.position.y + PAD + node.height! > bottom)
        bottom = node.position.y + PAD + node.height!;
      if (node.position.x + PAD + node.width! > right) right = node.position.x + PAD + node.width!;
      node.selected = false;
    }
    groupNode.position = {
      x: left,
      y: top,
    };
    groupNode.width = right - left;
    groupNode.height = bottom - top;
    crdt.applyChange((conn) => {
      const wnodes = conn.ws.get("nodes") as YArray<any>;
      wnodes.unshift([nodeToYMap(groupNode)]);
      const selectedNodesById = new Map(selectedNodes.map((n) => [n.id, n]));
      for (const node of wnodes) {
        const feNode = selectedNodesById.get(node.get("id"));
        if (feNode) {
          const pos = feNode.position;
          node.set("position", {
            x: pos.x - left,
            y: pos.y - top,
          });
          node.set("parentId", groupNode.id);
          node.set("extent", "parent");
        }
      }
    });
    crdt.onFENodesChange?.([
      ...selectedNodes.map((n) => ({
        id: n.id,
        type: "select" as const,
        selected: false,
      })),
      { id: groupNode.id, type: "select" as const, selected: true },
    ]);
  }
  function ungroupSelection() {
    const groups = Object.fromEntries(
      nodes
        .filter((n) => n.selected && n.type === "node_group" && !n.parentId)
        .map((n) => [n.id, n]),
    );
    const childNodeIds = nodes.filter((n) => n.parentId && n.parentId in groups).map((n) => n.id);
    crdt.applyChange((conn) => {
      const wnodes = conn.ws.get("nodes") as YArray<YMap<any>>;
      for (const node of wnodes) {
        const g = groups[node.get("parentId") as string];
        if (!g) continue;
        const posValue = node.get("position");
        // Yjs position values can be either a plain object or a Y.Map with a toJSON method.
        const pos = (posValue.toJSON ? posValue.toJSON() : posValue) as XYPosition;
        node.set("position", {
          x: pos.x + g.position.x,
          y: pos.y + g.position.y,
        });
        node.delete("parentId");
        node.delete("extent");
      }
      const groupIndices: number[] = wnodes
        .map((n: any, idx: number) => ({ id: n.get("id"), idx }))
        .filter(({ id }: { id: string }) => id in groups)
        .map(({ idx }: { idx: number }) => idx);
      groupIndices.sort((a, b) => b - a);
      for (const groupIdx of groupIndices) {
        wnodes.delete(groupIdx, 1);
      }
    });
    crdt.onFENodesChange?.(
      childNodeIds.map((id) => ({
        id,
        type: "select" as const,
        selected: true,
      })),
    );
  }
  if (!isStatic && !permissions.isLoading && !permissions.read) {
    return (
      <div className="workspace">
        <div className="hero min-h-screen">
          <div className="card bg-base-100 shadow-sm">
            <div className="card-body">
              <h2 className="card-title">No access</h2>
              <p>You do not have permission to view this workspace.</p>
              <div className="card-actions justify-end">
                <Link to="/" className="btn btn-primary">
                  Back
                </Link>
              </div>
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className={`workspace${canWrite ? "" : " read-only"}`}>
      <div className="workspace-body">
        <div
          className="reactflow-container"
          onDragOver={canWrite ? onDragOver : undefined}
          onMouseMove={onMouseMove}
          onDrop={canWrite ? onDrop : undefined}
          ref={reactFlowContainer}
        >
          {!isStatic && <title>{shortPath}</title>}
          {workspaceReady && workspace ? (
            <LynxKiteState.Provider value={workspaceContextValue}>
              <LynxKiteNodeState.Provider value={nodeStateContextValue}>
                <ReactFlow
                  nodes={nodes}
                  edges={autoConnect.renderedEdges}
                  nodeTypes={nodeTypes}
                  edgeTypes={edgeTypes}
                  fitView
                  nodesDraggable={canWrite}
                  nodesConnectable={canWrite}
                  elementsSelectable={true}
                  deleteKeyCode={canWrite ? ["Backspace", "Delete"] : null}
                  onNodesChange={onNodesChange}
                  onEdgesChange={crdt?.onFEEdgesChange}
                  onConnect={canWrite ? onConnect : undefined}
                  onNodeClick={zoomToReadableNode}
                  onSelectionDragStart={() => setIsAreaSelecting(true)}
                  onSelectionDragStop={() => setIsAreaSelecting(false)}
                  onSelectionEnd={() => setIsAreaSelecting(false)}
                  onNodeDrag={canWrite ? autoConnect.onNodeDrag : undefined}
                  onNodeDragStop={canWrite ? autoConnect.onNodeDragStop : undefined}
                  onMove={onMove}
                  proOptions={{ hideAttribution: true }}
                  maxZoom={10}
                  minZoom={0.1}
                  zoomOnScroll={true}
                  panOnScroll={false}
                  panOnDrag={[0]}
                  selectionOnDrag={false}
                  preventScrolling={true}
                  onlyRenderVisibleElements={true}
                  defaultEdgeOptions={defaultEdgeOptions}
                  fitViewOptions={fitViewOptions}
                >
                  <Background
                    variant={BackgroundVariant.Dots}
                    gap={GRID_SIZE}
                    size={6}
                    color="#f0f0f0"
                    bgColor="#fafafa"
                    offset={3}
                  />
                </ReactFlow>
              </LynxKiteNodeState.Provider>
            </LynxKiteState.Provider>
          ) : (
            <div className="workspace-loading">Loading workspace...</div>
          )}
          {message && (
            <div className="workspace-message">
              <span className="close" onClick={() => setMessage(null)}>
                <Close />
              </span>
              {message}
            </div>
          )}
        </div>
        {!isStatic && (
          <>
            {
              <div className={`activity-toggle${barOpen ? " hidden" : ""}`} inert={barOpen}>
                <Tooltip doc="Show tools">
                  <button type="button" aria-label="Show toolbar" onClick={() => setBarOpen(true)}>
                    <BarExpandIcon />
                  </button>
                </Tooltip>
                <WorkspaceProgress path={path} enabled={Boolean(crdt?.ws)} />
                {canWrite && crdt?.ws && (
                  <>
                    <Tooltip doc="Run the workspace automatically after every change">
                      <label className="activity-autorun">
                        <span>Auto run</span>
                        <input
                          type="checkbox"
                          checked={!crdt.ws.paused}
                          onChange={(e) => crdt.setPausedState(!e.target.checked)}
                        />
                      </label>
                    </Tooltip>
                    <Tooltip doc="Re-run the workspace (R)">
                      <button type="button" aria-label="Re-run" onClick={executeWorkspace}>
                        <RestartIcon />
                      </button>
                    </Tooltip>
                  </>
                )}
                <Tooltip doc="Close workspace and go back to the folder">
                  <Link className="activity-home" to={parentDirUrl} aria-label="Back to folder">
                    <img alt="" src={favicon} />
                  </Link>
                </Tooltip>
              </div>
            }
            {
              <nav className={`tool-rail${barOpen ? "" : " closed"}`} inert={!barOpen}>
                <div className="rail-inner">
                  <div className="rail-header">
                    <div className="rail-heading">
                      <Tooltip doc="Close workspace and go back to the folder">
                        <Link className="rail-home" to={parentDirUrl} aria-label="close">
                          <img alt="" src={favicon} />
                        </Link>
                      </Tooltip>
                      <span className="rail-title">{shortPath}</span>
                    </div>
                    <Tooltip doc="Hide tools">
                      <button
                        type="button"
                        className="rail-collapse"
                        aria-label="Hide toolbar"
                        onClick={() => {
                          setBarOpen(false);
                        }}
                      >
                        <BarCollapseIcon />
                      </button>
                    </Tooltip>
                  </div>
                  <WorkspaceProgress path={path} enabled={Boolean(crdt?.ws)} />
                  {crdt?.ws && (
                    <>
                      {/* Read-only users only have the assistant, so they need no tabs. */}
                      {canWrite && (
                        <div className="rail-tabs" role="tablist">
                          <RailTab
                            doc="Boxes: click or drag a box to add it"
                            label="Boxes"
                            active={panel === "boxes"}
                            onClick={() => setActivePanel("boxes")}
                          >
                            <BoxesIcon />
                          </RailTab>
                          {config.assistant_available && (
                            <RailTab
                              doc="Chat with the assistant"
                              label="Chat"
                              active={panel === "assistant"}
                              onClick={() => setActivePanel("assistant")}
                            >
                              <RobotIcon />
                            </RailTab>
                          )}
                          <RailTab
                            doc="Run controls, editing tools and settings"
                            label="Others"
                            active={panel === "others"}
                            onClick={() => setActivePanel("others")}
                          >
                            <SettingsIcon />
                          </RailTab>
                        </div>
                      )}
                      {panel === "boxes" && (
                        <div className="rail-panel boxes-panel">
                          {categoryHierarchy ? (
                            <div className="node-search">
                              <NodeSearchInternal
                                categoryHierarchy={categoryHierarchy}
                                onClick={(meta) => addNodeFromPanel(meta)}
                                autoFocus={true}
                                focusKey={searchFocusKey}
                                draggableBoxes={true}
                              />
                            </div>
                          ) : (
                            <div className="rail-empty">Loading boxes...</div>
                          )}
                        </div>
                      )}
                      {panel === "assistant" && config.assistant_available && (
                        <div className="rail-panel">
                          <Suspense fallback={<aside className="assistant-panel" />}>
                            <Assistant
                              crdtWorkspace={crdt}
                              selectedNodeIds={crdt.selectedNodeIds}
                              workspacePath={path}
                              canWrite={canWrite}
                            />
                          </Suspense>
                        </div>
                      )}
                      {panel === "others" && (
                        <>
                          <div className="rail-section">
                            <div className="rail-section-title">Run</div>
                            <div className="rail-row">
                              <ActivityButton
                                label={crdt.ws.paused ? "Resume" : "Pause"}
                                doc={
                                  crdt.ws.paused
                                    ? "Resume automatic execution"
                                    : "Pause automatic execution"
                                }
                                onClick={() => crdt.setPausedState(!crdt.ws?.paused)}
                              >
                                {crdt.ws.paused ? <PlayIcon /> : <PauseIcon />}
                              </ActivityButton>
                              <ActivityButton
                                label="Re-run"
                                doc="Re-run the workspace"
                                onClick={executeWorkspace}
                              >
                                <RestartIcon />
                              </ActivityButton>
                            </div>
                          </div>
                          <div className="rail-section">
                            <div className="rail-section-title">Tools</div>
                            {
                              <>
                                <ActivityButton
                                  label="Group"
                                  doc="Group selected nodes"
                                  disabled={selectedNodeCount < 2}
                                  onClick={groupSelection}
                                  name="groupBtn"
                                >
                                  <GroupIcon />
                                </ActivityButton>
                                <ActivityButton
                                  label="Ungroup"
                                  doc="Ungroup selected nodes"
                                  disabled={!isAnyGroupSelected}
                                  onClick={ungroupSelection}
                                  name="ungroupBtn"
                                >
                                  <UngroupIcon />
                                </ActivityButton>
                                <ActivityButton
                                  label="Change box type"
                                  doc="Change selected box to a different box"
                                  disabled={selectedNodeCount !== 1}
                                  onClick={changeBox}
                                >
                                  <ChangeTypeIcon />
                                </ActivityButton>
                                <ActivityButton
                                  label="Delete"
                                  doc="Delete selected nodes and edges"
                                  disabled={selectedNodeCount === 0}
                                  onClick={deleteSelection}
                                >
                                  <DeleteIcon />
                                </ActivityButton>
                                <ActivityButton
                                  label="Undo"
                                  doc="Undo the last change (Ctrl+Z)"
                                  disabled={!canWrite}
                                  onClick={() => crdt?.undo()}
                                  name="undoBtn"
                                >
                                  <UndoIcon />
                                </ActivityButton>
                                <ActivityButton
                                  label="Redo"
                                  doc="Redo the last undone change (Ctrl+Y)"
                                  disabled={!canWrite}
                                  onClick={() => crdt?.redo()}
                                  name="redoBtn"
                                >
                                  <RedoIcon />
                                </ActivityButton>
                                <ActivityButton
                                  label={gridSnapEnabled ? "Grid snap: on" : "Grid snap: off"}
                                  doc={
                                    gridSnapEnabled
                                      ? "Disable grid snapping"
                                      : "Enable grid snapping"
                                  }
                                  onClick={() => setGridSnapEnabled(!gridSnapEnabled)}
                                >
                                  {gridSnapEnabled ? <GridIcon /> : <GridOffIcon />}
                                </ActivityButton>
                              </>
                            }
                          </div>
                          <div className="rail-section">
                            <ActivityButton
                              label="Settings"
                              doc="Settings: environment and execution options"
                              active={settingsOpen}
                              onClick={() => setSettingsOpen((o) => !o)}
                            >
                              <SettingsIcon />
                            </ActivityButton>
                            {settingsOpen && (
                              <div className="rail-settings">
                                <EnvironmentSelector
                                  options={Object.keys(catalog.data || {})}
                                  value={currentEnv}
                                  onChange={crdt.setEnv}
                                />
                                <ExecutionOptions
                                  env={currentEnv}
                                  value={crdt.ws.execution_options}
                                  onChange={crdt.setExecutionOptions}
                                />
                              </div>
                            )}
                          </div>
                        </>
                      )}
                    </>
                  )}
                  <div className="rail-spacer" />
                  <div className="rail-footer">
                    <UserMenu dropdownClass="dropdown-left dropdown-end" />
                  </div>
                </div>
              </nav>
            }
          </>
        )}
      </div>
    </div>
  );
}

function RailTab(props: {
  label: string;
  doc: string;
  active: boolean;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <Tooltip doc={props.doc}>
      <button
        type="button"
        role="tab"
        aria-selected={props.active}
        className={`rail-tab${props.active ? " active" : ""}`}
        onClick={props.onClick}
      >
        {props.children}
        <span>{props.label}</span>
      </button>
    </Tooltip>
  );
}

function ActivityButton(props: {
  label: string;
  doc: string;
  active?: boolean;
  disabled?: boolean;
  name?: string;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <Tooltip doc={props.doc}>
      <button
        className={`activity-button${props.active ? " active" : ""}`}
        aria-pressed={props.active}
        disabled={props.disabled}
        name={props.name}
        onClick={props.onClick}
      >
        {props.children}
        <span>{props.label}</span>
      </button>
    </Tooltip>
  );
}
