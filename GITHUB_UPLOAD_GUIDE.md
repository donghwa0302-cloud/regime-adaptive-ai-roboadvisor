# Windows CMD 업로드 가이드

팀 코드·기여자 표시·라이선스·파생 그래프와 수치의 공개 권한을 먼저 확인합니다. 권한 확인 전에는 공개 저장소로 전송하지 않습니다. 개인 작업 폴더나 기존 Git 이력을 복사하지 않습니다.

공개 승인 후 GitHub에서 비어 있는 regime-adaptive-ai-roboadvisor 저장소를 생성하고, 아래 OWNER를 본인 또는 팀 조직 이름으로 교체합니다. 이 문서는 명령 예시이며 자동 실행되지 않습니다.

~~~cmd
cd /d "dist\github\regime-adaptive-ai-roboadvisor"
git init -b main
git status --short
git add --all
git diff --cached --stat
git diff --cached --name-only
git commit -m "Add REGIME AI research portfolio"
git remote add origin https://github.com/OWNER/regime-adaptive-ai-roboadvisor.git
git push -u origin main
~~~

커밋 전에 Git 작성자 이메일의 공개 범위를 확인하고, 필요하면 GitHub의 비공개용 noreply 주소를 Git 설정에 사용합니다. 브라우저 업로드와 일반 Git push의 파일 크기 제한은 공식 안내를 확인하세요. [GitHub 대용량 파일 안내](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
