import subprocess
import sys
import time
import math

REMOTE = "origin"
BRANCH = "fresh-upload"
FILES_PER_COMMIT = 20  # adjust as needed

def run(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return result.returncode, result.stdout.strip(), result.stderr.strip()

def main():
    # Undo the last commit but keep files staged
    print("Resetting last commit...")
    run("git reset --soft HEAD~1")
    
    # Get all staged files
    code, output, err = run("git diff --cached --name-only")
    if not output:
        print("No staged files found!")
        return
    
    files = output.split('\n')
    total_files = len(files)
    num_commits = math.ceil(total_files / FILES_PER_COMMIT)
    
    print(f"Found {total_files} files, will create {num_commits} commits")
    
    # Unstage all files
    run("git reset HEAD")
    
    for i in range(num_commits):
        start = i * FILES_PER_COMMIT
        end = min(start + FILES_PER_COMMIT, total_files)
        chunk = files[start:end]
        
        print(f"\nCommit {i+1}/{num_commits}: files {start+1}-{end}")
        
        # Stage this chunk
        for f in chunk:
            run(f'git add "{f}"')
        
        # Commit
        run(f'git commit -m "Part {i+1}/{num_commits}"')
        
        # Push
        print("Pushing...")
        code, out, err = run(f"git push {REMOTE} {BRANCH}")
        
        if code != 0:
            print(f"Push failed: {err}")
            sys.exit(1)
        
        time.sleep(1)
    
    print("\nAll done!")

if __name__ == "__main__":
    main()