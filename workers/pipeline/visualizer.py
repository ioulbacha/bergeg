import os
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

class Visualizer:
    def __init__(self, camera_id: int, data_root: str):
        self.camera_id = camera_id
        self.data_root = os.path.abspath(data_root)
        self.vis_dir = os.path.join(self.data_root, "visualisation", f"camera_{camera_id}")
        self.results_dir = os.path.join(self.data_root, "results", f"camera_{camera_id}")
        
        os.makedirs(self.vis_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        # Persistent plot file paths (Overwritten each frame)
        self.vis_bar_path = os.path.join(self.vis_dir, "vehicle_stay_durations.png")
        self.vis_boxplot_path = os.path.join(self.vis_dir, "vehicle_stay_boxplot.png")
        self.vis_cumulative_path = os.path.join(self.vis_dir, "cumulative_tracking_stats.png")

    def draw_detailed_detections(self, frame: np.ndarray, detections: list) -> np.ndarray:
        """Annotates frame with bounding boxes, labels, and durations."""
        annotated = frame.copy()
        for det in detections:
            box = det.get("box", [])
            if len(box) != 4:
                continue

            x1, y1, x2, y2 = map(int, box)
            track_id = det.get("visit_id") or det.get("track_id")
            cls_name = det.get("class", "vehicle")
            conf = det.get("confidence", 0.0)
            duration = det.get("duration_seconds", 0.0)

            # Green Bounding Box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            lbl_id = f"ID: {track_id} | {cls_name}" if track_id is not None else f"Untracked | {cls_name}"
            lbl_conf = f"Conf: {conf:.2f}"
            lbl_dur = f"Stay: {duration:.1f}s"

            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.45
            thick = 1

            cv2.rectangle(annotated, (x1, y1 - 45), (x1 + 140, y1), (0, 0, 0), -1)
            cv2.putText(annotated, lbl_id, (x1 + 2, y1 - 30), font, scale, (255, 255, 0), thick)
            cv2.putText(annotated, lbl_conf, (x1 + 2, y1 - 16), font, scale, (0, 255, 255), thick)
            cv2.putText(annotated, lbl_dur, (x1 + 2, y1 - 2), font, scale, (255, 0, 255), thick)

        return annotated

    def update_duration_bar_chart(self, aggregated_vehicles: dict):
        """Persistent Bar Chart: Stay Duration Per Tracked Vehicle."""
        if not aggregated_vehicles:
            return

        track_ids = [str(tid) for tid in aggregated_vehicles.keys()]
        durations = [float(stats["max_duration"]) for stats in aggregated_vehicles.values()]

        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(track_ids, durations, color='teal', edgecolor='black', alpha=0.75)
        
        ax.set_xlabel('Vehicle Track ID', fontsize=11, fontweight='bold')
        ax.set_ylabel('Stay Duration (seconds)', fontsize=11, fontweight='bold')
        ax.set_title(f'Vehicle Stay Duration per Track ID - Camera {self.camera_id}', fontsize=13, fontweight='bold')
        ax.grid(axis='y', linestyle='--', alpha=0.6)

        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}s',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(self.vis_bar_path, dpi=120)
        plt.close(fig)

    def update_duration_boxplot(self, aggregated_vehicles: dict):
        """Persistent Box Plot: Distribution of Stay Durations."""
        if not aggregated_vehicles:
            return

        durations = [float(stats["max_duration"]) for stats in aggregated_vehicles.values()]
        if not durations:
            return

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.boxplot(
            durations,
            vert=True,
            patch_artist=True,
            boxprops=dict(facecolor='lightblue', color='navy', alpha=0.7),
            medianprops=dict(color='red', linewidth=2),
            whiskerprops=dict(color='navy', linewidth=1.5),
            capprops=dict(color='navy', linewidth=1.5)
        )

        x_jitter = np.random.normal(1, 0.03, size=len(durations))
        ax.scatter(x_jitter, durations, alpha=0.6, color='darkred', zorder=3)

        ax.set_title(f'Stay Duration Distribution - Camera {self.camera_id}', fontsize=13, fontweight='bold')
        ax.set_ylabel('Duration (seconds)', fontsize=11, fontweight='bold')
        ax.set_xticklabels([f'Vehicles (N={len(durations)})'])
        ax.grid(axis='y', linestyle='--', alpha=0.6)

        plt.tight_layout()
        plt.savefig(self.vis_boxplot_path, dpi=120)
        plt.close(fig)

    def update_cumulative_stats(self, aggregated_vehicles: dict):
        """Persistent Scatter Plot: Track ID Stability vs Max Stay Duration."""
        if not aggregated_vehicles:
            return

        fig, ax = plt.subplots(figsize=(9, 5))
        for ordinal, (tid, data) in enumerate(aggregated_vehicles.items(), start=1):
            ax.scatter(
                ordinal,
                float(data["max_duration"]), 
                s=max(int(data["frame_count"]) * 15, 40), 
                alpha=0.65, 
                edgecolors='black'
            )

        ax.set_xlabel('Vehicle visit (ordinal)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Max Stay Duration (seconds)', fontsize=11, fontweight='bold')
        ax.set_title(f'Cumulative Tracking Metrics - Camera {self.camera_id}', fontsize=13, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.5)

        plt.tight_layout()
        plt.savefig(self.vis_cumulative_path, dpi=120)
        plt.close(fig)

    def generate_all_visualizations(
        self, 
        frame_uid: str, 
        raw_frame: np.ndarray, 
        filtered_detections: list, 
        aggregated_vehicles: dict
    ) -> dict:
        # 1. Save frame result image standard ONLY to results/
        annotated_frame = self.draw_detailed_detections(raw_frame, filtered_detections)
        results_path = os.path.join(self.results_dir, f"{frame_uid}_results.jpg")
        cv2.imwrite(results_path, annotated_frame)

        # 2. Update persistent visualization placeholders (overwritten continuously)
        self.update_duration_bar_chart(aggregated_vehicles)
        self.update_duration_boxplot(aggregated_vehicles)
        self.update_cumulative_stats(aggregated_vehicles)

        # Set permissions
        for path in [results_path, self.vis_bar_path, self.vis_boxplot_path, self.vis_cumulative_path]:
            if os.path.exists(path):
                try:
                    os.chmod(path, 0o666)
                except Exception:
                    pass

        return {
            "results": os.path.relpath(results_path, self.data_root),
            "vis_bar": os.path.relpath(self.vis_bar_path, self.data_root),
            "vis_boxplot": os.path.relpath(self.vis_boxplot_path, self.data_root),
            "vis_cumulative": os.path.relpath(self.vis_cumulative_path, self.data_root)
        }
