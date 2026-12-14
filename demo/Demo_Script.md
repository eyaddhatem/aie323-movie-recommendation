# Demo script (target 4 minutes, record your voice over the screen capture)
App: https://huggingface.co/spaces/eyaddhatem/movie-recommendation-audience-mining
Open the direct app link first and let it finish loading (15-20 s) before you start recording.

**0:00-0:25 Intro (slide 1 or the app header).**
"This is my AIE323 Project 5: movie recommendation and audience mining on MovieLens, 100 thousand ratings from 610 users on 9,700 movies. The matrix is 98% empty, so the question is how well we can fill it in."

**0:25-1:05 Data and method (slides 2-3).**
"Most ratings are positive and a few users give half of all ratings, so I measure per user. I split each user's ratings 70/10/20, fit everything on training only, tune on validation and open the test set once."

**1:05-1:45 Results (slide 4).**
"ItemCF has the best RMSE, 0.866, but for top-10 ranking user-based CF wins with NDCG 0.195, twice the popularity baseline. Best rating accuracy is not best ranking. Ranking by raw predicted rating failed completely until I damped predictions for movies with few neighbours: NDCG went from 0.005 to 0.116 on validation."

**1:45-2:30 App: recommendations (screen: app, Recommend tab).**
"In the app I click the Sci-fi fan example profile. The sidebar shows the five movies rated, and the table is produced live by the user-based model: Empire Strikes Back, Return of the Jedi, then well-loved classics. I can switch the model to item-based, genre-based or popularity, change how many movies, or filter by genre. Below the list the app places me in the closest audience group, using the same z-scored genre shares that k-means was trained on." (SVD is compared in the notebook only; the app offers UserCF, ItemCF, genre content and popularity.)

**2:30-3:10 App: What-If tab.**
"The What-If simulator changes the profile and shows how the top 10 moves. If I change The Matrix from five stars to one, only a quarter of the list stays the same. These are model predictions, not causes."

**3:10-3:40 App: assistant tab.**
Type: "Which model has the best NDCG@10?" then "Describe the user clusters".
"The assistant bot answers from my result files and shows its evidence line, so every number can be checked."
Then ask "How many ratings does Toy Story have?" and "Which cluster likes horror?".
"Every answer is computed from the data or the saved results at the moment I ask. If a Gemini key is configured (the caption shows ✨ Gemini on), Gemini rewords the answer, but every number in its reply is checked against my results; if it invents a number the app shows the verified answer instead. Without a key the app gives the verified answers, as here."

**3:40-4:00 Segments, limits, close (slides 5 and 8).**
"K-means found four audiences, but the silhouette is only 0.12, so they are tendencies. Main limits: random split, small data, offline metrics. Next steps: temporal split, hybrid content model, diversity re-ranking. Thank you."

## Screen-capture checklist
- Record at 1280x720 or larger; close other tabs; zoom the app to 110%.
- Order: slides 1-4, app (3 tabs), slides 5 and 8.
- Screenshots to use if live recording fails: live_app_recommend.png, live_app_whatif.png, live_app_assistant.png (in this folder).
- A captioned screen recording that follows this script is in `AIE323_Project5_Demo.mp4`, with the captions also in `AIE323_Project5_Demo.srt` if you want to record your voice over it.
