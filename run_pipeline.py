import os
import subprocess
import shutil
from pathlib import Path


def find_esd_dir(root_dir):
    """Finds the step_N folder under root_dir that actually contains .root files.

    ESD .root files live in step_2 for every production sampled so far; step_3/step_4 are
    consistently empty (leftover from an earlier stage-numbering scheme). Prefer step_2, but
    fall back to step_3/step_4 if a batch ever deviates from that.
    """
    root_dir = Path(root_dir)
    for step in ("step_2", "step_3", "step_4"):
        candidate = root_dir / step
        if candidate.is_dir() and any(candidate.glob("*.root")):
            return candidate
    # Nothing found yet (e.g. dir doesn't exist) -- default to step_2, the observed norm.
    return root_dir / "step_2"


class CaloDreamPipeline:
    def __init__(self, root_dir, scripts_dir, output_dir):
        """
        Manages the shower processing pipeline for CaloDREAM.

        :param root_dir: Path to the 'Resultados' folder containing the Lorenzetti steps
        :param scripts_dir: Path where the analysis scripts are saved
        :param output_dir: Path to save the generated H5 files without messing up the workspace
        """
        self.root_dir = Path(root_dir).expanduser()
        self.scripts_dir = Path(scripts_dir).expanduser()
        self.output_dir = Path(output_dir).expanduser()

        self.esd_dir = find_esd_dir(self.root_dir)

        # Ensures that the final outputs folder exists
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_step_1(self, step_size=2000):
        """Executes the filtering of ROOT files and generates the master H5 file."""
        print("\n" + "="*60)
        print(" [STEP 1] Running Process_Showers_Multifiles.py")
        print("="*60)
        
        script_path = self.scripts_dir / "Process_Showers_Multifiles.py"
        
        # Builds the command exactly as your script expects
        command = [
            "python3", str(script_path),
            "--input_dir", str(self.esd_dir),
            "--step", str(step_size)
        ]
        
        # Executes from scripts_dir to keep chunks and master in the same folder for now
        subprocess.run(command, cwd=self.scripts_dir, check=True)
        
        master_file = self.scripts_dir / "Master_ESD.h5"
        if not master_file.exists():
            raise FileNotFoundError(f"[Error] The expected master file was not generated in: {master_file}")
            
        print(f"\n[Success] Step 1 complete. Master generated at: {master_file}")

    def run_step_2(self):
        """Executes the conversion of the master H5 to the final CaloDREAM format."""
        print("\n" + "="*60)
        print(" [STEP 2] Running Convert_to_shower_data.py")
        print("="*60)
        
        script_path = self.scripts_dir / "Convert_to_shower_data.py"
        
        command = [
            "python3", str(script_path)
        ]
        
        # Executes in the scripts directory, as convert_to_final_format_2.py searches
        # for the 'Master_ESD.h5' file locally using a fixed path.
        subprocess.run(command, cwd=self.scripts_dir, check=True)
        
        final_file = self.scripts_dir / "Shower_data_Electron.h5"
        if not final_file.exists():
            raise FileNotFoundError(f"[Error] The expected final file was not found in: {final_file}")
            
        print(f"\n[Success] Step 2 complete. Final format generated at: {final_file}")

    def organize_final_files(self):
        """Moves the generated H5 files to the final destination folder and cleans up intermediate chunks."""
        print("\n" + "="*60)
        print(" [STEP 3] Organizing Workspace and Cleaning Up Chunks")
        print("="*60)
        
        master_source = self.scripts_dir / "Master_ESD.h5"
        final_source = self.scripts_dir / "Shower_data_Electron.h5"
        
        # Moving heavy files to the final results folder
        print(f"Moving outputs to: {self.output_dir}")
        shutil.move(str(master_source), str(self.output_dir / "Master_ESD.h5"))
        shutil.move(str(final_source), str(self.output_dir / "Shower_data_Electron.h5"))
        
        # Cleaning up small 'showers_*_to_*.h5' chunk files left in the script folder
        print("Cleaning up temporary chunk files...")
        for chunk_file in self.scripts_dir.glob("showers_*_to_*.h5"):
            chunk_file.unlink()
            
        print("[Success] Workspace cleaned and results saved successfully!")

    def run_full_pipeline(self, step_size=2000):
        """Triggers the entire production chain in sequence."""
        try:
            self.run_step_1(step_size)
            self.run_step_2()
            self.organize_final_files()
            print("\n Pipeline completed with 100% success!")
        except Exception as e:
            print(f"\n[PIPELINE FAILURE] An error occurred during execution:\n{e}")


if __name__ == "__main__":
    # Environment path configuration
    RESULTS_DIR = "~/Documentos/Simulacoes/Lorenzetti/Resultados"
    SCRIPTS_DIR = "~/Documentos/Simulacoes/Projetos/Project_Lorenzetti,_CaloDREAM_MadAnalysis/root_analysis_Lorenzetti/20kEventos/Teste"
    FINAL_OUTPUT_DIR = "~/Documentos/Simulacoes/Projetos/Project_Lorenzetti,_CaloDREAM_MadAnalysis/root_analysis_Lorenzetti/20kEventos/Teste"
    
    # Initializes the class and runs
    pipeline = CaloDreamPipeline(
        root_dir=RESULTS_DIR,
        scripts_dir=SCRIPTS_DIR,
        output_dir=FINAL_OUTPUT_DIR
    )
    
    # Runs the full process (adjust step_size if you want to change uproot's chunk size)
    pipeline.run_full_pipeline(step_size=2000)
