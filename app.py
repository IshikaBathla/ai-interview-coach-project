from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer('all-MiniLM-L6-v2')
print("What is Machine learning")
correct_answer = "Machine learning is a field of AI that allows systems to learn from data."
keywords = ["data", "learning", "model", "ai"]
user_answer=input("Enter your answer:")
user_answer = user_answer.lower()
missing=[]
for word in keywords:
    if word not in user_answer:
        missing.append(word)
if len(missing) == 0:
    print("All key concepts covered")
else:
    print("Missing keywords:", missing)
penalty=len(missing)*0.05
emb1=model.encode(correct_answer)
emb2=model.encode(user_answer)
score=util.cos_sim(emb1, emb2)
final_score=score.item()
final_score=final_score-penalty
if len(user_answer.split()) < 6:
    print("Answer too short")
    final_score = final_score - 0.1
if final_score < 0:
    final_score = 0
print("Final Score:", final_score)

if final_score > 0.8:
    print("Good answer")
elif final_score > 0.5:
    print("Average answer")
else:
    print("Poor answer")